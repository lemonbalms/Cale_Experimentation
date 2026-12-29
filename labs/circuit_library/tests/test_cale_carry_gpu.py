import pytest

torch = pytest.importorskip("torch")
from experiments.cale import carry_gpu as g


def fixture():
    x = torch.randn(
        (8, 94, 192), generator=torch.Generator().manual_seed(488)
    ).bfloat16()
    x[:, :-40] = 1
    pos = {"tag": [-26, -19], "other": [-40, -33], "near": [-23, -16]}
    return x, pos


def test_exact_distance_matches_context_not_native_transfer():
    x, pos = fixture()
    original = x.clone()
    for mode, mask in g.p.MODES.items():
        q = {}
        v = g.context(x, pos, mode, 1, q)
        a, b = v["A"], v["both"]
        ix = torch.arange(8)
        for bit, expected in ((mask, a), (mask ^ 4, b)):
            assert torch.equal(x[ix ^ bit][:, pos["tag"]], expected[:, pos["tag"]])
        for name in g.p.SITES:
            for variant in (".n0", ".n1"):

                def dist(k, a=a, v=v):
                    return (v[k].double() - a.double()).norm(dim=-1)

                torch.testing.assert_close(
                    dist(name), dist(name + variant), atol=1e-12, rtol=1e-12
                )
        assert q["context"]["error"] < 1e-9
        assert torch.equal(a[:, pos["tag"][1]], v["first"][:, pos["tag"][1]])
        assert torch.equal(b[:, pos["tag"][1]], v["second"][:, pos["tag"][1]])
        assert torch.equal(a[:, pos["tag"]], v["other"][:, pos["tag"]])
        assert torch.equal(original, x)
        with pytest.raises(ValueError, match="future donor"):
            g.context(x, pos, mode, 0, {})
    x[4:, pos["tag"]] = x[:4, pos["tag"]]
    neg = g.context(x, pos, "moved", 0, {})
    assert torch.equal(neg["A"], neg["both"])


def test_cross_reconstructs_endpoints_and_independent_storage():
    a, pos = fixture()
    b = a.roll(1, 0)
    block = g.path(a, b, pos, {})
    mask = torch.ones(94, dtype=torch.bool)
    mask[pos["tag"]] = False
    for name, x, y in [("block", b, a), ("keep", a, b)]:
        assert torch.equal(block[name][:, mask], x[:, mask])
        assert torch.equal(block[name][:, ~mask], y[:, ~mask])
        for suffix in (".n0", ".n1"):
            assert torch.equal(block[name + suffix][:, mask], x[:, mask])
    block["block"].zero_()
    block["keep"].zero_()
    assert torch.equal(block["rescue"], b)
    assert torch.equal(block["revert"], a)
    assert torch.equal(block["near"][:, pos["near"]], a[:, pos["near"]])
    lock = g.lock(b.clone(), a, "first", pos)
    assert torch.equal(lock[:, :-26], a[:, :-26])
    assert torch.equal(lock[:, -26:], b[:, -26:])


def test_invalid_recovery_must_stop():
    keys = g.g.keys(g.specs(1))
    v = torch.zeros(len(keys), 8, 4)
    g.validate(v, 1, "aligned")
    for k in ("live.rescue", "lock.revert.fixed", "lock.A", "live.both"):
        bad = v.clone()
        bad[keys.index(k), 0, 3] = 1
        with pytest.raises(ValueError):
            g.validate(bad, 1, "aligned")
