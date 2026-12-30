"""Check the split, the changed background rule and the inferential budget."""

import json

from experiments.cale import pivot_lime as p
from experiments.cale import pivot_ruler as ruler


def test_new_stems_middle_and_complete_sets_for_each_panel():
    assert p.spec() == json.loads((p.ROOT / "pivot-lime-inputs.json").read_bytes())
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
    ] == [180, 178, 166, 179]
    assert all(len(ruler.layout(rows, j, 4)) == 32 for j in range(3))


def test_two_origins_keep_stream_one_fixed_and_use_all_eight_vertices():
    for order in p.ORIGINS.values():
        start, *singles, end = order
        assert all(m & 2 == 0 for m in order)
        assert [start ^ m for m in singles] == [1, 4, 8] and start ^ end == 13
    assert set().union(*p.ORIGINS.values()) == set(p.MASKS)
    assert p.columns(0) == [494, 58, 129, 138, 167, 365, 446, 308]
    assert p.columns(31) == [223, 116, 507, 377, 344, 418, 180, 274]
    assert [p.members(x) for x in p.GROUPS[:-1]] == [[i] for i in range(8)]
    assert p.members("rest") == list(range(1, 8))
    assert (
        32 * 2 * len(p.GROUPS) * len(p.TESTS) * len(p.METRICS) * 6 == 152064 <= p.FAMILY
    )
