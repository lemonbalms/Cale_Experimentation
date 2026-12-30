"""Verify novelty and exact cue, endpoint and control coverage."""

import json

from experiments.cale import pivot_anise as p


def test_only_the_designated_positions_vary():
    five, six, middle = p.history()
    assert p.spec() == json.loads((p.ROOT / "pivot-anise-inputs.json").read_bytes())
    for panel in range(2):
        batches = [p.words(panel, k) for k in range(3)]
        for i, items in enumerate(zip(*batches, strict=True)):
            m, n = p.stems()[panel * 96 + i]
            assert n in p.LETTERS and len(m) == 4 and m.count("AC"[i % 2]) == 1
            assert len(set(m.upper() + "BD" + n)) == 7
            assert sum(c.islower() for c in m) == 2
            assert frozenset(m) not in middle
            middle.add(frozenset(m))
            words = [w for row in items for w in row]
            assert [w[0] + w[-1] for w in words] == [c.replace("N", n) for c in p.CODES]
            assert all(w[1:5] == m for w in words)
            short = {frozenset(w[:5]) for w in words} | {
                frozenset(w[1:]) for w in words
            }
            full = {frozenset(w) for w in words}
            assert (
                len(full) == len(short) == 3
                and five.isdisjoint(short)
                and six.isdisjoint(full)
            )
            five.update(short)
            six.update(full)


def test_counted_comparisons_and_control_families():
    assert (
        len(p.GROUPS) == 3
        and len(set(sum(p.GROUPS, ()))) == 6
        and p.GROUPS[0] == (223, 140)
    )
    assert set(p.LABELS) == {"copy_first", "copy_last", "report_first", "report_last"}
    assert len(p.EFFECTS) == 28 and len(p.PARTS) == 8
    assert p.TAILS == 67968 <= p.FAMILY
    assert len(p.stems()) == 192
