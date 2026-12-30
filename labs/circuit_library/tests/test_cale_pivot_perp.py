import pytest


def test_rotations_are_deterministic_and_preserve_zero_and_sparse_updates():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_perp_gpu as g

    z = t.ones(4, 2048, dtype=t.bfloat16)
    changed = z.clone()
    changed[1, 0] = 1.5
    changed[2, 2] = 0.25
    changed[3, :] = 1.125
    u, stats = g.perpendicular(z, changed)
    assert not stats[:, 1].any()
    assert u.shape == (4, 2, 2048) and (u[0] == 1).all()
    assert t.equal(g.perpendicular(z, changed)[0], u)
    assert (u[:, 0] + u[:, 1] == 2 * z).all()
    assert (stats[:, 0] == stats[:, 2]).all() and (stats[:, 0] == stats[:, 4]).all()
    assert not stats[:, [3, 5]].any()
