import pytest

torch = pytest.importorskip("torch")

from experiments.cale import pivot_senna_gpu as g


def test_matched_endpoints_preserve_the_signed_coordinate_and_recover():
    rng = torch.Generator().manual_seed(626)
    v = torch.linalg.qr(torch.randn((128, 3), generator=rng, dtype=torch.double)).Q.T
    a = torch.randn((64, 128), generator=rng).bfloat16()
    alpha = torch.linspace(-2, 2, 64, dtype=torch.double)
    alpha[0] = 0
    arms, grams = g.controls(a, alpha, v)
    assert arms[:, 0].equal(a[0].expand(5, -1))
    assert arms[0].equal((a.double() + alpha[:, None] * v[0]).bfloat16())
    for z, gram in enumerate(grams):
        delta = (arms[:, z::2].double() - a[z::2].double()).flatten(1)
        assert torch.allclose(delta @ delta.T, torch.tensor(gram, dtype=torch.double))
