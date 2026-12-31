import json

import pytest

from experiments.cale import pivot_readsplit as p


def test_disjoint_stems_and_contrasts():
    assert p.spec() == json.loads((p.ROOT / "pivot-readsplit-inputs.json").read_bytes())
    assert (
        len(set(json.loads((p.ROOT / "pivot-readsplit-tokens.json").read_bytes()))) == 3
    )
    new = {frozenset(w) for s in p.stems() for w in p.panels(s)}
    assert len(new) == 960 and new.isdisjoint(p.prev.used()[2])
    assert new.isdisjoint(
        frozenset(q)
        for s in p.prev.stems()
        for k in (0, 2)
        for q in p.prev.w.diction.prev.variants(s)[k]
    )
    assert len(set(p.ARMS)) == len(p.ARMS) == 153
    assert p.CALLS[38:] == (1390, 1550)
    assert set(p.ARMS[:73]) == set(p.w.ARMS)


def test_head_masks_are_complementary():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_readsplit_gpu as g

    x = t.randn(2, 64, 4096)
    for j in range(4):
        r = g.lesion(x, "last", j)
        h = g.lesion(x, "prefix", j)
        z = x.clone()
        z[:, :, j * 1024 : (j + 1) * 1024] = 0
        assert g.join(x, z, "last").equal(r)
        assert g.join(x, z, "prefix").equal(h)
        assert t.equal(r[:, -1], z[:, -1]) and t.equal(h[:, :-1], z[:, :-1])
        assert t.equal(r[:, :-1], x[:, :-1]) and t.equal(h[:, -1], x[:, -1])
    a = x[:, -1].reshape(2, 32, 128)
    b = -a
    for j in range(32):
        add = g.splice(a, b, j)
        omit = g.splice(b, a, j)
        assert t.equal(add[:, j], b[:, j]) and t.equal(omit[:, j], a[:, j])
        assert t.equal(g.splice(add, omit, j), a)
        assert t.equal(g.splice(omit, add, j), b)
