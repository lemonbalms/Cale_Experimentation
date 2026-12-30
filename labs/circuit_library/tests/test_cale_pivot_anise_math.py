import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_anise_math as g


def test_minimum_norm_residual_and_controls():
    torch.manual_seed(573)
    mats = [torch.randn(4, 32) for _ in range(3)]
    bases = [g.axes(w) for w in mats]
    x, y = torch.randn(7, 32), torch.randn(7, 32)
    moves, target = g.project(bases, x, y)
    w = mats[0].double()
    ref = torch.linalg.pinv(w) @ w
    assert torch.allclose(moves[0, 6], x.double() @ ref)
    assert torch.allclose(moves[0, 7], y.double() @ ref)
    assert torch.allclose(
        (x.double() - moves[0, 6]) @ w.T, torch.zeros_like(target[6]), atol=1e-10
    )
    for j in range(4):
        got = moves[0, j] @ w.T
        assert torch.allclose(got[:, j], (x.double() @ w.T)[:, j])
        assert got[:, [k for k in range(4) if j != k]].abs().max() < 1e-10
    assert torch.allclose(moves[1], -moves[2])
    for j in range(2):
        basis = bases[j + 1][2]
        assert torch.allclose(moves[j + 3] @ basis.T @ basis, moves[j + 3])


def test_physical_matching_after_rounding_keeps_zeros():
    torch.manual_seed(574)
    base = torch.randn(8, 128).bfloat16().double()
    bases = [g.axes(torch.randn(4, 128)) for _ in range(3)]
    delta = torch.randn(8, 128)
    delta[0] = 0
    motion, target = g.project(bases, delta, delta)
    post = g.match(base, motion, torch.bfloat16)
    assert post.dtype == torch.bfloat16 and post[0].equal((base + motion[0]).bfloat16())
    assert (post[:, :, 0].double() == base[0]).all()
    gram = g.gram(post.double() - base, bases[0][0], target)
    for group in gram:
        norms = torch.tensor(group["gram"]).diagonal(dim1=1, dim2=2).sqrt()
        assert (norms / norms[:, :1] - 1).abs().max() < 0.02
