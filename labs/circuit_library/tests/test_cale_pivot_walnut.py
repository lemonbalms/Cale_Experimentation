"""Check the split, the three-factor design and the inferential budget."""

import json

from experiments.cale import pivot_ruler as ruler
from experiments.cale import pivot_walnut as p


def test_new_stems_middle_and_complete_sets_for_each_panel():
    assert p.spec() == json.loads((p.ROOT / "pivot-walnut-inputs.json").read_bytes())
    five, six, middle = p.history()
    rows = p.pairs()
    local = set()
    for i, row in enumerate(rows):
        a, b = row
        assert a[:-1] == b[:-1] and {a[-1], b[-1]} == set("AC" if i < 192 else "BD")
        assert set(a[:-1]).isdisjoint("ABCD")
        assert frozenset(a[:-1]) not in five and frozenset(a[1:5]) not in middle
        middle.add(frozenset(a[1:5]))
        for word in row:
            assert len(set(word)) == 6 and frozenset(word) not in six
            six.add(frozenset(word))
        for part in (a[:-1], a[1:], b[1:]):
            assert frozenset(part) not in local
            local.add(frozenset(part))
    assert len(rows) == 384
    assert [
        sum(
            frozenset(w[1:]) in five for row in rows[96 * k : 96 * (k + 1)] for w in row
        )
        for k in range(4)
    ] == [181, 178, 170, 171]
    assert all(len(ruler.layout(rows, j, 4)) == 32 for j in range(3))


def test_all_conditional_directions_and_fixed_family():
    assert p.MASKS == (0, 13)
    assert len(p.EDGES) == 32 and len(p.MIX_EDGES) == 8
    for i, a in enumerate(p.LABELS[:8]):
        for bit, k in [(1, "P"), (2, "T"), (4, "R")]:
            b = p.LABELS[i ^ bit]
            assert p.EDGES[a + "_" + b] == (a, b, k)
    for a, b in [("P", "PT"), ("PR", "PTR")]:
        for s, t in [("S", "U"), ("U", "S")]:
            assert p.EDGES[a + "_" + a + s] == (a, a + s, s)
            assert p.EDGES[b + "_" + a + s] == (b, a + s, t)
    assert all(k in p.EDGES for pair in p.INTERACTIONS.values() for k in pair)
    assert all((y, x) in p.MIX_EDGES for x, y in p.MIX_EDGES)
    assert len(p.INTERACTIONS) == 6 and p.TAILS == 370560 <= p.FAMILY
