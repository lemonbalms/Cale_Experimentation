import pytest


def test_complement_recovers_orthogonal_remainder_and_doses_match():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_quill_path_gpu as g

    rng = t.Generator().manual_seed(382)
    z, cut, paired = t.randn(3, 64, 48, generator=rng)
    q, s = t.eye(48, dtype=t.double)[:, :6].split(3, dim=-1)
    bank, info = g.bridge(z, cut, paired, q, s)
    a, b, c, equal, repair, cross, rest, other, back = bank
    assert t.equal(a, z) and t.equal(b, cut) and t.equal(c, paired) and t.equal(back, z)
    assert t.equal(repair[:, :3], z[:, :3]) and t.equal(repair[:, 3:], cut[:, 3:])
    assert t.equal(rest[:, :3], cut[:, :3]) and t.equal(rest[:, 3:], z[:, 3:])
    assert t.equal(cross[:, :3], cut[:, :3]) and t.equal(other[:, :3], z[:, :3])
    assert t.allclose((equal - z).norm(dim=1), (cut - z).norm(dim=1), atol=1e-4)
    for target, matched in t.tensor(info["dose"]).flatten(0, 1):
        assert abs(target - matched) < 1e-4
    same, stats = g.bridge(z, z, z, q, s)
    assert all(t.equal(x, z) for x in same)
    assert t.tensor(stats["dose"]).sum() == 0
