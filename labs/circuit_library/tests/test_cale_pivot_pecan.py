"""Check the split, the independent reader test and the inferential budget."""

import json

from experiments.cale import pivot_pecan as p
from experiments.cale import pivot_ruler as ruler


def test_new_stems_middle_and_complete_sets_for_each_panel():
    assert p.spec() == json.loads((p.ROOT / "pivot-pecan-inputs.json").read_bytes())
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
    ] == [175, 175, 176, 175]
    assert all(len(ruler.layout(rows, j, 4)) == 32 for j in range(3))


def test_frozen_transfer_and_rescue_family():
    assert p.MASKS == (0, 13)
    assert p.PATHS["cut"] == p.PATHS["core"] == "02"
    assert p.MIXED == ("core", "full")
    assert p.TAILS == 115200 <= p.FAMILY
    effects = len(p.PATHS) * (len(p.CORNERS) + 1) + len(p.MIXED) * (
        7 + 2 * len(p.STATES) - 1
    )
    assert len(p.FRAMES) * len(p.PANELS) * 2 * effects * len(p.METRICS) * 6 == p.TAILS
