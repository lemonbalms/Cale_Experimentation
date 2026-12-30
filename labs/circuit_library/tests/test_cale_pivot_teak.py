"""Selection separation, group sizes, assignment and test family."""

import json

import pytest

from experiments.cale import pivot_ruler as ruler
from experiments.cale import pivot_teak as p


def test_no_overlap_across_wording_panels_and_history():
    assert p.spec() == json.loads((p.ROOT / "pivot-teak-inputs.json").read_bytes())
    rows = p.pairs()
    assert rows[:96] == p.old.pairs()[:96]
    five, six, mid = p.history()
    for idx, pair in enumerate(rows[96:]):
        a, b = pair
        assert a[:-1] == b[:-1] and {a[-1], b[-1]} == set("AC" if idx < 192 else "BD")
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


def test_deterministic_control_does_not_share_candidate_columns():
    data = p.select([0] * 512, [1] * 512)
    assert data == {
        "one": [0],
        "eight": list(range(8)),
        "wide": list(range(32)),
        "match": list(range(32, 40)),
    }
    scale = [1] * 512
    scale[127] = scale[411] = 4
    data = p.select([0] * 127 + [1] + [0] * 384, scale)
    assert data["one"] == [127] and data["match"][0] == 411


def test_precommitted_grid_size():
    contexts = sum(len(p.contexts(i)) for i in range(8, 40))
    assert contexts == 72 and all("axis" not in p.contexts(i) for i in range(8, 40, 2))
    arms = 1 + len(p.SETS) * (len(p.EDGES) + 2 * len(p.EDITS))
    assert arms == 41
    assert (
        contexts * 2 * len(p.METRICS) * 2 * (arms * 3 + len(p.COMPETE))
        == 109728
        <= p.FAMILY
    )
