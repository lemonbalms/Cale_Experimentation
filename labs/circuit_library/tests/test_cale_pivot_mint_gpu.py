"""Control geometry, archived bytes, head decomposition and arm definitions."""

import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_mint_gpu as g


def test_frozen_axis_deletion_and_one_component_rescue():
    torch.manual_seed(558)
    w = torch.randn(512, 128, dtype=torch.float64)
    u = torch.randn(128, dtype=w.dtype)
    u /= u.norm()
    b = g.blocks(w, u)
    assert (b["drop"] @ u).abs().max() < 1e-10
    assert torch.allclose(b["keep"] @ u, w @ u)
    assert torch.allclose(b["keep"] + b["drop"], w)
    assert torch.linalg.matrix_rank(b["keep"]) == 1
    a = torch.tensor(g.gram(-w, b["matrix.plus"] - w, b["matrix.minus"] - w))
    assert torch.allclose(a.diag(), a[0, 0].repeat(3))
    assert torch.allclose(a[0, 1:], torch.zeros(2), atol=1e-5)


def test_archive_returns_exact_original_weight(tmp_path):
    torch.manual_seed(555)
    w = torch.randn(2048, 4096, dtype=torch.bfloat16)
    origin = w.clone()
    originals, restore = g.save(tmp_path, 0, w)
    for j in (4, 5, 6):
        w[:, g.columns(j)] = 0
        assert originals[str(j)].equal(origin[:, g.columns(j)])
    assert not w.equal(origin)
    restore()
    assert w.equal(origin)
    with pytest.raises(ValueError):
        g.save(tmp_path, 0, w)


def test_screen_uses_true_paired_increments_and_separates_residual():
    torch.manual_seed(554)
    a = torch.randn(8, 8192, dtype=torch.float64)
    axis = g.g.prior.g.axis(torch.randn(8192, dtype=torch.float64))
    diff = a[::2] - a[1::2]
    s = [(diff @ axis)[:, None], diff[:, 6144:]]
    entries = [torch.stack((x, 2 * x, -2 * x), 1) for x in s]
    data = g.shares({"38": entries}, a, axis)
    for row in data["38"]:
        z = torch.tensor(row)
        assert torch.allclose(z[:, 0], z[:, 1:].sum(1))
        assert torch.allclose(z[:, 2], 2 * z[:, 0])


def test_dose_includes_both_prefix_and_last_and_each_ending():
    z = torch.zeros(4, 3, 2)
    z[..., 0] = 1
    z[:, 2, 0] = 3
    r = z.flip(-1)
    mask = torch.tensor([True, False, False, True])
    x = torch.tensor(g.dose(z, r, -r, [mask, ~mask]))
    assert x.shape == (2, 2, 3, 3)
    assert (x[:, 0, 0, 0] == 4).all() and (x[:, 1, 0, 0] == 18).all()
    assert (x[:, :, 0, 1:] == 0).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_parameter_bank_matches_projection_device_and_restores(tmp_path):
    torch.manual_seed(553)
    op = torch.nn.Linear(4096, 2048, bias=False, dtype=torch.bfloat16, device="cuda")
    saved = op.weight.detach().clone()
    with torch.inference_mode():
        params, restore, _ = g.configure(op, tmp_path, 1)
        for name in ("drop", "keep", "matrix.plus", "matrix.minus"):
            slab = op.weight[:, g.columns(5)]
            slab.copy_(params[name])
            assert params[name].device == slab.device and slab.equal(params[name])
        restore()
        assert saved.equal(op.weight)


def test_original_helpers_are_still_the_registered_protocol():
    assert g.g.base.g.port is g.g.port
    assert g.g.base.fold.Fold and g.g.base.cube.prior.ReusePrefix
    assert g.g.port.cli.cli and g.g.prior.g.iris.r.data
    assert g.arrow.directions(g.p.ROOT).shape == (3, 128)
    assert g.columns(5) == slice(640, 768)
