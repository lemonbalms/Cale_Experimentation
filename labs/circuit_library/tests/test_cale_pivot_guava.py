"""Check the split, the changed background rule and the inferential budget."""

import json

from experiments.cale import pivot_guava as p
from experiments.cale import pivot_ruler as ruler


def test_new_stems_middle_and_complete_sets_for_each_panel():
    assert p.spec() == json.loads((p.ROOT / "pivot-guava-inputs.json").read_bytes())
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
    ] == [178, 171, 164, 173]
    assert all(len(ruler.layout(rows, j, 4)) == 32 for j in range(3))


def test_two_fixed_columns_and_signed_contrast_budget():
    assert p.columns(0) == p.columns(31) == [129, 116]
    assert p.MASKS == (0, 13)
    assert p.FRAMES[::2] == tuple((*f[:2], "first") for f in p.FRAMES[1::2])
    assert all(sum(z.values()) == 0 for z in p.EFFECTS.values())
    assert all(sum(z) == 0 for z in p.CUES.values())
    assert len(p.SOURCES) == 2 and len(p.EFFECTS) == 27
    assert len(set(p.STATES)) == 14
    assert (
        16
        * 2
        * 2
        * 2
        * (len(p.CUES) + 4)
        * (len(p.EFFECTS) * 6 + len(p.TARGETS) * len(p.ERROR_PAIRS) * 2)
        == 230400
        <= p.FAMILY
    )
