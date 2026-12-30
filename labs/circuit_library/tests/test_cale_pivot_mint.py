"""Check the split, the three-factor design and the inferential budget."""

import json

from experiments.cale import pivot_mint as p
from experiments.cale import pivot_ruler as ruler


def test_new_stems_middle_and_complete_sets_for_each_panel():
    assert p.spec() == json.loads((p.ROOT / "pivot-mint-inputs.json").read_bytes())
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
        triple = m & set(p.LETTERS)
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
    ] == [87, 81, 142, 135]
    assert all(len(ruler.layout(rows, j, 4)) == 32 for j in range(3))


def test_all_estimands_and_controls_registered():
    assert p.TAILS == 74592 <= p.FAMILY
    assert len(set(p.MODES)) == 18 and len(p.ROUTES) == 6
    assert p.BASE["keep"] == "h5" and p.BASE["drop"] == "ref"
    assert set(p.SITES.values()) == {4, 5, 6}
    assert p.PANELS == ("AC1", "AC2", "BD1", "BD2")
