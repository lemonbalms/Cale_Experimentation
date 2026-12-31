import json

import pytest

from experiments.cale import pivot_lettergate as p


def test_matching_and_fresh_sets():
    assert p.spec() == json.loads(
        (p.ROOT / "pivot-lettergate-inputs.json").read_bytes()
    )
    assert (
        len(set(json.loads((p.ROOT / "pivot-lettergate-tokens.json").read_bytes())))
        == 3
    )
    fresh = {frozenset(w) for s in p.stems() for w in p.panels(s)}
    assert len(fresh) == 960 and fresh.isdisjoint(p.original.archive()[2])
    assert fresh.isdisjoint(
        frozenset(w) for s in p.original.stems() for w in p.panels(s)
    )
    assert fresh.isdisjoint(
        frozenset(w)
        for s in p.prev.stems()
        for c in (0, 2)
        for w in p.prev.diction.prev.variants(s)[c]
    )
    assert p.CALLS[-6:] == (40, 40, 40, 40, 550, 750)
    assert len(p.ARMS) == len(set(p.ARMS)) == 73
    for j in range(3):
        assert all(p.words(j, i) == p.words(j, i + 5) for i in range(5))


def test_column_restore_even_after_exception():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_lettergate_gpu as g

    t.manual_seed(766)
    ref = t.randn(5, 4096).bfloat16()
    w = ref.clone()
    for j in range(4):
        with pytest.raises(RuntimeError, match="rollback"), g.lesion(w, ref, j):
            assert not w[:, 1024 * j : 1024 * (j + 1)].any()
            assert not w.equal(ref)
            raise RuntimeError("rollback")
        assert w.equal(ref)


def test_every_head_selection():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_lettergate_gpu as g

    u, v = t.randn(2, 4, 32, 128).bfloat16()
    for k in range(16):
        z = g.mix(u, v, k)
        assert z.equal(g.mix(v, u, k ^ 15))
        for j in range(32):
            assert z[:, j].equal((v if k & (1 << (j // 8)) else u)[:, j])
