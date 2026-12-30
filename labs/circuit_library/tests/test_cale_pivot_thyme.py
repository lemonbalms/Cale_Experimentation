"""Check the split, the three-factor design and the inferential budget."""

import json

from experiments.cale import pivot_ruler as ruler
from experiments.cale import pivot_thyme as p


def test_new_stems_middle_and_complete_sets_for_each_panel():
    assert p.spec() == json.loads((p.ROOT / "pivot-thyme-inputs.json").read_bytes())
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
    ] == [181, 172, 176, 175]
    assert all(len(ruler.layout(rows, j, 4)) == 32 for j in range(3))


def test_locked_discovery_and_family():
    from experiments.cale import lab_plan

    bank = json.loads((p.ROOT / "pivot-thyme-screen.json").read_bytes())
    assert p.screen.select(bank["workers"]) == bank
    assert lab_plan.digest(bank) == p.SCREEN and p.SITES == bank["sites"]

    def score(k):
        return min(w["P"][p.STEPS.index(k)] for w in bank["workers"])

    assert sorted(p.STEPS[::2], key=score, reverse=True)[:2] == ["36a", "31a"]
    assert max(p.STEPS[1::2], key=score) == "34m"
    assert len(p.STEPS) == 78 and p.TAILS == 94848 <= p.FAMILY


def test_screen_uses_weaker_worker_and_breaks_ties_by_earlier_site():
    rows = []
    for j in range(3):
        curve = (
            [0.1, 0.15, 0.25, 0.15, 0.35, 0.0]
            if j
            else [0.3, 0.15, 0.25, 0.15, 0.15, 0.0]
        )
        series = curve + [0.0] * 72
        rows.append(
            {
                "job": j,
                "native": p.screen.NATIVE[j],
                "rule": p.screen.RULE,
                "P": series,
                "T": series,
            }
        )
    assert p.screen.select(rows)["sites"] == {"a": "1a", "m": "0m"}
