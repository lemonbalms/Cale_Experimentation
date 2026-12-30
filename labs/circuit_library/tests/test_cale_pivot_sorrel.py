"""Check the split, the three-factor design and the inferential budget."""

import json

from experiments.cale import pivot_ruler as ruler
from experiments.cale import pivot_sorrel as p


def test_new_stems_middle_and_complete_sets_for_each_panel():
    assert p.spec() == json.loads((p.ROOT / "pivot-sorrel-inputs.json").read_bytes())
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
    ] == [179, 178, 174, 174]
    assert all(len(ruler.layout(rows, j, 4)) == 32 for j in range(3))


def test_full_factorial_and_prespecified_tails():
    assert len(set(p.GRID)) == 64 and len(set(p.STEPS)) == 81
    assert p.MASKS == (0, 13) and p.BASE == 31
    assert p.TAILS == 172032 <= p.FAMILY
    assert all((h ^ d) ^ d == h for h in range(4) for d in p.CHANGES)
