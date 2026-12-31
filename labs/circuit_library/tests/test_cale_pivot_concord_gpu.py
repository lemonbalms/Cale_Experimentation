"""Verify subspace angles, rounding-aware controls, reload and head combinations."""

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import load_file, save_file

from experiments.cale import pivot_concord_gpu as gpu

p, weights = gpu.p, gpu.weights


def test_principal_vectors_are_selected_in_head_seven_coordinates():
    eye = torch.eye(65, dtype=torch.float64)
    basis = eye[:, :25]
    cos = torch.linspace(0.97, 0.02, 25, dtype=torch.float64)
    partner = basis * cos + eye[:, 25:50] * (1 - cos.square()).sqrt()
    parts, overlap = weights.split(basis.roll(8, 1), partner.roll(13, 1))
    assert torch.allclose(torch.tensor(overlap, dtype=cos.dtype), cos.square())
    for key, q in parts.items():
        assert (q.T @ q - torch.eye(q.shape[1])).abs().max() < 1e-10
        if key == "orthogonal":
            assert (q.T @ partner).abs().max() < 1e-10
        else:
            expected = basis[:, :12] if key == "near" else basis[:, 13:]
            assert (q @ q.T - expected @ expected.T).abs().max() < 1e-10
    with pytest.raises(ValueError, match="ambiguous"):
        weights.split(basis, basis)


def test_bf16_rounding_and_zero_direction_are_observable():
    g = torch.Generator().manual_seed(673)
    a, b, c = torch.randn(3, 16, 8, 1024, dtype=torch.bfloat16, generator=g)
    c[2, 1] = a[2, 1]
    b[5, 3] = a[5, 3]
    after, counts = weights.scale_to(a, b, c)
    real = (after.double() - a.double()).norm(dim=-1)
    assert real.equal(counts[..., 2])
    assert counts[2, 1, 1] == real[2, 1] == real[5, 3] == 0
    ok = counts[..., 0] * counts[..., 1] > 0
    assert ((real[ok] / counts[..., 0][ok] - 1).abs() < 0.01).all()


def test_edits_change_only_requested_columns_and_both_can_be_reloaded(tmp_path):
    g = torch.Generator().manual_seed(676)
    w = torch.randn(2048, 4096, dtype=torch.bfloat16, generator=g)
    rows = torch.randn(58, 2048, dtype=torch.bfloat16, generator=g)
    ops, meta = weights.build(w, rows, tmp_path, 0)
    assert len(meta["cos2"]) == 25 and ops["restore"].equal(w)
    for name, op in ops.items():
        changed = (
            (op != w).view(2048, 16, 256).any(2).any(0).nonzero().view(-1).tolist()
        )
        assert changed == {"restore": [], "bothOff": [6, 7], "sixOff": [6]}.get(
            name, [7]
        )
    s = tmp_path / "concord-0.safetensors"
    data = load_file(s)
    data["original6"][0, 0] += 10
    save_file(data, str(s))
    with pytest.raises(ValueError, match="saved components"):
        weights.build(w, rows, tmp_path, 0)


def test_control_origin_follows_the_exact_question_corner(monkeypatch):
    monkeypatch.setattr(gpu.core.base, "project", lambda w, *hs: torch.stack(hs) @ w.T)
    g = torch.Generator().manual_seed(670)
    a = torch.randn(48, 4, 8, generator=g)
    x = {"seven": a, "six": a[:16].clone(), "both": a[:16].clone()}
    x["six"][1:] *= 2
    x["both"][1:] *= 3
    ops = {
        s: torch.randn(128, 8, generator=g)
        for s in (*p.prior.STATES, *p.BANDS, "bothOff", "sixOff")
    }
    y, sizes = gpu.projections(ops["restore"], ops, x)
    assert tuple(y) == p.NAMES
    for name, points in {
        "six": "six",
        "cut": "seven",
        "both6": "both",
        "bothOff": "both",
    }.items():
        key = {"six": "restore", "both6": "sixOff"}.get(name, name)
        for i, c in enumerate(p.CORE):
            assert torch.allclose(y[p.arm(name, *c)], x[points][i] @ ops[key].T)
    for key, (target, control) in p.MATCHES.items():
        for i, c in enumerate(p.CORE):
            orig = y[p.arm("restore", *c)]
            distances = torch.stack(
                [
                    (y[p.arm(k, *c)].double() - orig.double()).norm(dim=-1)
                    for k in (target, control, key)
                ],
                -1,
            )
            assert torch.equal(
                distances, torch.tensor(sizes[key][i], dtype=torch.float64)
            )
