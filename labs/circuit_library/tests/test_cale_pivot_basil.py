"""Check the split, the three-factor design and the inferential budget."""

import json

from experiments.cale import pivot_basil as p
from experiments.cale import pivot_ruler as ruler


def test_new_stems_middle_and_complete_sets_for_each_panel():
    assert p.spec() == json.loads((p.ROOT / "pivot-basil-inputs.json").read_bytes())
    five, six, middle = p.history()
    rows = p.pairs()
    local = set()
    triples = set()
    for i, row in enumerate(rows):
        a, b = row
        assert a[:-1] == b[:-1] and {a[-1], b[-1]} == set("AC" if i < 192 else "BD")
        m = frozenset(a[1:5])
        letters = "BD" if i < 192 else "AC"
        assert a[0] in p.LETTERS and m & set("ABCD") == {letters[i % 2]}
        triple = m & set(p.LETTERS)
        assert len(triple) == 3 and triple not in triples
        triples.add(triple)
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
    ] == [126, 132, 153, 152]
    assert all(len(ruler.layout(rows, j, 4)) == 32 for j in range(3))


def test_retain_prior_sites_order_and_test_family():
    from experiments.cale import lab_plan

    assert p.PLAN["prior_protocol"] == lab_plan.digest(p.old.PLAN)
    assert p.old.VARIANTS == ("actual", "plus", "minus")
    assert p.old.TAILS == 94848 <= p.old.FAMILY
    assert p.old.PATHS["all"] == p.old.EARLY + p.old.LATE
    assert p.old.PATHS["cut"] == p.old.PATHS["early"]
    assert p.old.CONTRASTS == {"via": ("early", "cut"), "extra": ("all", "am")}
