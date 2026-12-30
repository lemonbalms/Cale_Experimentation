import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_cress_axis as a


def test_tangent_uses_the_four_groupwise_normalizers():
    gen = torch.Generator().manual_seed(901)

    def sample(*dims):
        return torch.randn(*dims, dtype=torch.float64, generator=gen) * 0.3

    x = sample(8, 32)
    p = (sample(32), sample(4, 32), sample(32, 4), sample(3, 8))
    v, c = a.tangent(x, p)
    assert v.shape == (3, 32)
    assert torch.allclose(v.norm(dim=1), torch.ones(3))
    assert all(abs(q - r) < 1e-6 for q, r in c)
    eps = 1e-5
    shift = sample(32)
    df = (
        (a.smooth(x + eps * shift, *p) - a.smooth(x - eps * shift, *p)) / (2 * eps)
    ).mean(0)
    assert torch.allclose(
        df, (v.double() @ shift) * torch.tensor(c, dtype=torch.double)[:, 0], atol=1e-7
    )
