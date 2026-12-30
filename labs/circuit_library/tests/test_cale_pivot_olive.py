"""Selection separation, group sizes, assignment and test family."""

import json

import pytest

from experiments.cale import pivot_olive as p
from experiments.cale import pivot_ruler as ruler


def test_no_overlap_across_wording_panels_and_history():
    assert p.spec() == json.loads((p.ROOT / "pivot-olive-inputs.json").read_bytes())
    rows = p.pairs()
    five, six, mid = p.history()
    for idx, pair in enumerate(rows):
        a, b = pair
        assert a[:-1] == b[:-1] and {a[-1], b[-1]} == set(
            "AC" if 96 <= idx < 288 else "BD"
        )
        assert a[0] not in "ABCD" and a[4] not in "ABCD"
        assert frozenset(a[1:5]) not in mid
        mid.add(frozenset(a[1:5]))
        for w in pair:
            assert frozenset(w) not in six
            assert frozenset(w[:-1]) not in five and frozenset(w[1:]) not in five
        for w in pair:
            six.add(frozenset(w))
            five.update([frozenset(w[:-1]), frozenset(w[1:])])
    for j in range(3):
        blocks = ruler.layout(rows, j, 5)
        assert len(blocks) == 40 and blocks[:24] == ruler.layout(rows[:288], j)
        assert all(
            len(words) == 64 and frame == p.FRAMES[i % 8]
            for i, (words, frame) in enumerate(blocks)
        )
    with pytest.raises(ValueError):
        ruler.layout(rows, 1)


def test_second_selection_and_controls_are_sealed_separately():
    a = p.select([0] * 512, [1] * 512)
    assert a["AC"] == [494, 58, 129, 138, 167, 365, 446, 308]
    assert a["BD"] == list(range(8)) and a["BDmatch"] == list(range(32, 40))
    for k in ("AC", "BD"):
        assert a[k + "one"] + a[k + "rest"] == a[k]
        assert set(a[k]).isdisjoint(a[k + "match"])


def test_number_of_directional_tests():
    arms = 1 + len(p.SETS) * len(p.EDGES) + 4 * len(p.SOURCES)
    assert arms == 49 and 32 * 2 * 3 * 2 * (arms * 3 + 12) == 61056 <= p.FAMILY
