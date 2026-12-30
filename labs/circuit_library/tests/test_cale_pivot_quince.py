"""Check the split, the changed background rule and the inferential budget."""

import json

from experiments.cale import pivot_quince as p
from experiments.cale import pivot_ruler as ruler


def test_new_stems_middle_and_complete_sets_for_each_panel():
    assert p.spec() == json.loads((p.ROOT / "pivot-quince-inputs.json").read_bytes())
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
    ] == [177, 181, 177, 179]
    assert all(len(ruler.layout(rows, j, 4)) == 32 for j in range(3))


def test_full_family_and_complementary_rescues():
    assert p.COLUMNS == {"AC": 129, "BD": 116}
    assert len(p.STATES) == 10 and len(p.EFFECTS) == 16
    assert p.TAILS == 460800 <= p.FAMILY
    assert p.LIMIT == 2
    assert len(p.FRAMES) * len(p.PANELS) * 2 * 5 * 16 * 5 * 3 * 6 == p.TAILS
    for group in p.GROUPS:
        for name, other in [("direct", "gate"), ("gate", "direct")]:
            assert p.EFFECTS[name + group] == ("full", name + group)
            assert p.EFFECTS["add_" + name + group] == (other + group, "both" + group)
