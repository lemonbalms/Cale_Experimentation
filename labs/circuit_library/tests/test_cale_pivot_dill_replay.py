import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_dill_replay as r


def test_crossed_cue_and_physical_norm_matches():
    torch.manual_seed(577)
    x, y = torch.randn(2, 64, 4, dtype=torch.float64)
    y *= 2
    donor = torch.randn(4, 64, 4, dtype=x.dtype)
    bank = r.lib.unit(torch.randn(2, 4, dtype=x.dtype))
    codes = r.prepare(x, y, donor, bank)
    assert codes[0].equal(x) and codes[3].equal(y)
    assert torch.allclose(r.lib.unit(codes[1]), r.lib.unit(x)) and torch.allclose(
        r.lib.unit(codes[2]), r.lib.unit(y)
    )
    assert torch.allclose(codes[1].norm(dim=1), y.norm(dim=1)) and torch.allclose(
        codes[2].norm(dim=1), x.norm(dim=1)
    )
    assert torch.allclose(codes[4:8], r.lib.unit(donor))
    assert codes[8].equal(bank[0].expand_as(x))
    bases = [r.a.axes.axes(torch.randn(4, 128)) for _ in range(3)]
    orig = torch.randn(64, 128).bfloat16()
    edited, geo = r.realize(orig, codes, bases)
    assert edited.shape == (5, 10, 64, 128) and len(geo) == 2
    for z in geo:
        q = torch.tensor(z["gram"]).diagonal(dim1=-2, dim2=-1).sqrt()
        assert (q / q[list(r.REFERENCE), 0:1] - 1).abs().max() < 0.01


def test_prior_stem_is_paired_but_uses_opposite_wording():
    v = torch.arange(2 * 2 * 2 * 2 * 96 * 4).reshape(2, 2, 2, 2, 96, 4)
    for i in range(16):
        for job in range(3):
            y = r.donors_for(v, i, job)
            for c in range(4):
                assert y[c, 0::2].equal(
                    v[i // 8, 1 - i // 2 % 2, c // 2, c % 2, job::3]
                )
                assert y[c, 0::2].equal(y[c, 1::2])
