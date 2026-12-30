import pytest

from experiments.cale import pivot_turn as p


def test_frozen_sensitivity_keeps_the_same_subjects():
    assert p.spec()["prior"] == p.port.spec()
    assert p.FAMILY >= 3 * 4 * 50


def test_opposite_quarter_turns_are_orthogonal_after_rounding():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_turn_gpu as g

    rng = t.Generator().manual_seed(104)
    z = t.randn(12, 8192, generator=rng, dtype=t.bfloat16)
    target = z + 0.04 * t.randn(12, 8192, generator=rng, dtype=t.bfloat16)
    x = target.float() - z.float()
    vectors = []
    for side in p.SIDES:
        out, stats = g.rotate(z, target, side=side)
        u = out.float() - z.float()
        vectors.append(u)
        assert (abs(stats[:, 1]) < 0.03 * stats[:, 0]).all()
        assert (abs(u.norm(dim=-1) / x.norm(dim=-1) - 1) < 0.03).all()
    assert ((vectors[0] * vectors[1]).sum(-1) < 0).all()
