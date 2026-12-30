"""Check the split, the three-factor design and the inferential budget."""

import json

from experiments.cale import pivot_clove as p
from experiments.cale import pivot_ruler as ruler


def test_new_stems_middle_and_complete_sets_for_each_panel():
    assert p.spec() == json.loads((p.ROOT / "pivot-clove-inputs.json").read_bytes())
    five, six, middle = p.history()
    rows = p.pairs()
    local = set()
    triples = set()
    for i, row in enumerate(rows):
        a, b = row
        assert a[:-1] == b[:-1] and {a[-1], b[-1]} == set("AC" if i < 192 else "BD")
        m = frozenset(a[1:5])
        letters = "BD" if i < 192 else "AC"
        assert a[0] in p.LETTERS and m & set("ABCD") == (
            set(letters) if i % 2 else {letters[i // 2 % 2]}
        )
        assert len(set(a.upper())) == 6 and sum(c.islower() for c in a) == 1
        assert any(c.islower() for c in m)
        triple = m - set("ABCD")
        key = (len(triple) == 2 and letters, triple)
        assert len(triple) == 3 - i % 2 and key not in triples
        triples.add(key)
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
    ] == [0, 0, 0, 0]
    assert all(len(ruler.layout(rows, j, 4)) == 32 for j in range(3))


def test_complete_factorial_and_fixed_test_budget():
    assert len(p.MODES) == len(set(p.MODES)) == 28
    assert p.TAILS == 82944 <= p.FAMILY
    assert p.EDGES == {
        "R0": ("empty", "rest"),
        "R1": ("only", "full"),
        "U0": ("empty", "only"),
        "U1": ("rest", "full"),
    }
    assert len(p.PROBES) == 10 and len(p.DIFFS) == 6
    assert not set(p.DIFFS) & set(p.PROBES)
    assert {x for pair in p.DIFFS.values() for x in pair} <= set(p.PROBES)
    assert {x for pair in p.STAGES.values() for x in pair} <= set(p.ROUTES)
    assert all(
        bg + e + "." + t in p.MODES
        for bg in ("", "off")
        for e in p.EDGES
        for t in ("plus", "minus")
    )
