"""Check the split, the changed background rule and the inferential budget."""

import json

from experiments.cale import pivot_plum as p
from experiments.cale import pivot_ruler as ruler


def test_new_stems_middle_and_complete_sets_for_each_panel():
    assert p.spec() == json.loads((p.ROOT / "pivot-plum-inputs.json").read_bytes())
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
    ] == [171, 178, 171, 168]
    assert all(len(ruler.layout(rows, j, 4)) == 32 for j in range(3))


def test_fixed_membership_and_tail_inventory():
    assert p.columns(15)["one"] == [494] and p.columns(16)["one"] == [223]
    assert len(p.columns(31)["rest"]) == 7
    n = len(p.PATHS) + len(p.CUTS) + 1
    assert 32 * 2 * 2 * len(p.METRICS) * 2 * (3 * n + len(p.CUTS)) == 106496 <= p.FAMILY
