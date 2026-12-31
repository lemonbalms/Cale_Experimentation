"""A known four-corner circuit, including layout-only and pure-D transfers."""

import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_phrasing_gpu as gpu

p = gpu.p


def example():
    a = torch.zeros(64, 256, dtype=torch.bfloat16)
    order = torch.tensor([1, -1] * 32)
    x, y = {}, {}
    for q, table in [(1, x), (-1, y)]:
        for i, key in enumerate(p.CORNERS):
            w = a.clone()
            w[:, 0] = 5
            w[:, 1] = q
            w[:, 2] = order * 3
            w[:, 3] = (i + 1) * order * q
            w[:, 25] = order * q
            table[p.arm(*key)] = w
    return x, y


def test_patching_only_d_and_removing_selected_directions_commutes_with_known_labels():
    x, y = example()
    m = gpu.edits(x, y, torch.eye(256, dtype=torch.double)[:, :25])
    for key, corner in p.CONDITIONS.items():
        n = p.arm(*corner)
        for suffix, j in zip("MLD", [0, 2, 3], strict=True):
            expected = x[n].clone()
            expected[:, j] = 0
            assert m[key + "." + suffix].equal(expected)
        if "_" in key:
            assert m["only_" + key].equal(x[n])
    assert m["restoreD"].equal(x["native"])
    assert m["restoreRest"].equal(x[p.arm(*p.CONDITIONS["swap"])])
    assert m["flip"][0, :4].tolist() == [5, 1, 3, -1]
    assert m["flip"][1, 25] == 1
    assert m["base.MD"][0, :4].tolist() == [0, 1, 3, 0]


def test_layout_change_cannot_transfer_through_the_interaction():
    x, y = example()
    label = p.arm(*p.CONDITIONS["put_late"])
    for a in (x, y):
        a[label] = a["native"].clone()
        a[label][:, 2] *= 2
    m = gpu.edits(x, y, torch.eye(256, dtype=torch.double)[:, :25])
    assert not x[label].equal(x["native"])
    assert m["only_put_late"].equal(x["native"])


def test_replay_matches_full_projection_and_control_length():
    gen = torch.Generator().manual_seed(p.SEED)
    x, y = [
        {
            p.arm(*k): torch.randn(64, 256, dtype=torch.bfloat16, generator=gen)
            for k in p.CORNERS
        }
        for _ in range(2)
    ]
    w = torch.randn(2048, 4096, dtype=torch.bfloat16, generator=gen)
    full = torch.randn(64, 4096, dtype=torch.bfloat16, generator=gen)
    gpu.prior.columns(full).copy_(x["native"])
    m = gpu.edits(x, y, torch.eye(256, dtype=torch.double)[:, :25])
    out, sizes = gpu.project(w, full, m)
    assert tuple(out) == p.NAMES
    for k in ("matchQ", "matchL"):
        a = torch.tensor(sizes[k], dtype=torch.double)
        assert torch.equal(
            a[:, 2], (out[k].double() - out["native"].double()).norm(dim=1)
        )
        assert ((a[:, 2] / a[:, 0] - 1).abs() < 0.05).all()
