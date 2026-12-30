"""Verify the fresh, counterbalanced samples and fixed hypotheses."""

import json

from experiments.cale import pivot_fir as p


def test_disjoint_frozen_panels():
    assert p.spec() == json.loads((p.ROOT / "pivot-fir-inputs.json").read_bytes())
    assert p.IDS == (58, 82) and len(p.pairs()) == 288
    five, six, mid = map(set, p.history())
    assert p.pairs()[192:] == p.old.pairs()[:96]
    for a, b in p.pairs()[:192]:
        assert a[:-1] == b[:-1] and {a[-1], b[-1]} == set("AC")
        assert len(set(a)) == len(set(b)) == 6
        assert len(set(a[1:4]) & set("BD")) == 1
        m = frozenset(a[1:5])
        assert m not in mid
        mid.add(m)
        f = {frozenset(q) for w in (a, b) for q in (w[:-1], w[1:])}
        s = {frozenset(w) for w in (a, b)}
        assert len(f) == 3 and f.isdisjoint(five)
        assert len(s) == 2 and s.isdisjoint(six)
        five.update(f)
        six.update(s)


def test_all_route_crossings_and_readouts_are_locked():
    assert len(set(p.CELLS)) == 14 and len(set(p.REPAIR)) == 24
    assert p.SOURCES == ("pulse", "pulse.plus", "pulse.minus")
    assert p.PANELS == ("primary", "repeat", "replay")
    assert p.ARMS[:2] == ("native.clean", "15")
    assert len(set(p.ARMS)) == 5
    for a, b in zip(p.FRAMES[::2], p.FRAMES[1::2], strict=True):
        assert a[:2] == b[:2] and (a[2], b[2]) == ("first", "last")
