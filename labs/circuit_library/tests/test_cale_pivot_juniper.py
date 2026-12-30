"""Check the disjoint screen and the counterbalanced order contrast."""

import json

from experiments.cale import pivot_juniper as p


def test_order_crossover_and_disjoint_sets():
    items = p.pairs()
    assert p.spec() == json.loads((p.ROOT / "pivot-juniper-inputs.json").read_bytes())
    five, six, mid = p.history()
    found = [set() for _ in range(3)]
    for i, pair in enumerate(items):
        assert pair[0][:-1] == pair[1][:-1]
        assert "A" in [x[-1] for x in pair]
        if i < 192:
            assert {x[-1] for x in pair} == {"A", "C"}
        else:
            for x, y in zip(items[i - 96], pair, strict=True):
                assert y == x[:4] + "C" + ("A" if x[-1] == "A" else x[-2])
        for w in pair:
            assert len(set(w)) == 6 and len(set(w[1:4]) & set("BD")) == 1
            found[0].update([frozenset(w[:-1]), frozenset(w[1:])])
            found[1].add(frozenset(w))
            found[2].add(frozenset(w[1:5]))
    assert list(map(len, found)) == [768, 480, 288]
    assert all(a.isdisjoint(b) for a, b in zip(found, (five, six, mid), strict=True))


def test_select_by_worst_case_over_wordings_and_restorations():
    rows = []
    for i in range(8):
        v = [32, 2, 12] if i % 2 == 0 else [-1, -32, -12]
        rows.append({q: v + [0] * 509 for q in ("open", "remove")})
    sets = p.select([rows] * 3)["sets"]
    assert sets["first"] == [0] and sets["last"] == [1] and sets["joint"] == [2]
    rows[5]["remove"][2] = 1
    # Channel 1 now has the largest minimum (2/32 versus 1/32 for 0).
    assert p.select([rows] * 3)["sets"]["joint"] == [1]
    rows[0]["open"][1] = 1
    assert p.select([rows] * 3)["sets"]["joint"] == [0]
