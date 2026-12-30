"""Check the held-out input boundary and the number of planned comparisons."""

import json

from experiments.cale import pivot_yew as p


def test_first_three_panels_disjoint_from_history_and_each_other():
    assert p.spec() == json.loads((p.ROOT / "pivot-yew-inputs.json").read_bytes())
    five, six, mid = map(set, p.capacity.p.history())
    for a, b in p.old.pairs():
        mid.add(frozenset(a[1:5]))
        for w in (a, b):
            five.update((frozenset(w[:5]), frozenset(w[1:])))
            six.add(frozenset(w))
    assert len(p.pairs()) == 288
    for a, b in p.pairs():
        assert a[:5] == b[:5] and {a[-1], b[-1]} == set("AC")
        m = frozenset(a[1:5])
        assert m not in mid
        mid.add(m)
        f = {frozenset(w[i : i + 5]) for w in (a, b) for i in (0, 1)}
        assert len(f) == 3 and five.isdisjoint(f)
        five.update(f)
        for w in (a, b):
            assert len(set(w)) == 6 and frozenset(w) not in six
            six.add(frozenset(w))


def test_sign_family_and_minimum_opportunities():
    n = len(p.PANELS) * len(p.FRAMES) * 2 * len(p.DOSES) * len(p.CONTEXTS) * 2 * 2
    assert n * (len(p.BRANCHES) * 5 + 3) == 13824 <= p.FAMILY
    assert p.capacity.minimum(p.FAMILY) == 20
