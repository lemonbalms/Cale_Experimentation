"""Check disjoint held-out stems and unambiguous bit encodings."""

import json

from experiments.cale import pivot_larch as p


def test_all_stems_are_unseen_and_matched():
    rows = p.pairs()
    before, full, middle = p.history()
    new = set()
    five = set()
    six = set()
    for i in range(96):
        a, b, c = [rows[g * 96 + i] for g in range(3)]
        assert b[0][1:5] == c[0][1:5] and b[0][0] not in "ABCD"
        assert c[0][0] == "BD"[i % 2]
        for pair in (a, b):
            mid = frozenset(pair[0][1:5])
            assert mid not in middle and mid not in new
            new.add(mid)
        for group, panel in zip((a, b, c), p.PANELS, strict=True):
            assert group[0][:-1] == group[1][:-1]
            assert set(panel) == {w[-1] for w in group}
            for w in group:
                assert len(set(w)) == 6
                five.update([frozenset(w[1:]), frozenset(w[:-1])])
                six.add(frozenset(w))
    assert len(five) == 672 and len(six) == 576 and len(new) == 192
    assert five.isdisjoint(before) and six.isdisjoint(full)
    assert p.spec() == json.loads((p.ROOT / "pivot-larch-inputs.json").read_bytes())


def test_grid_is_complete():
    cells = p.NAMES + p.MIXES + p.NULLS
    assert len(set(cells)) == len(cells) == 68
    for q in range(4):
        assert f"z{q}.m{q * 5}" in cells
        for z in (0, 3):
            assert all(f"z{z}.m{q + 4 * h}" in cells for h in range(4))
