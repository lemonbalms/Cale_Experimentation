import numpy as np

from experiments.cale import match_transitions as m


def test_wrong_starts_ties_and_other_answers_are_outside_switch_set():
    y = np.zeros(8, dtype=int)
    wins = {
        "base": np.array([0, 0, 0, 0, 1, 4, 0, 0]),
        "edit": np.array([1, 1, 1, 1, 1, 1, 4, 2]),
        "block": np.array([0, 0, 1, 4, 0, 0, 0, 0]),
        "keep": np.array([1, 2, 1, 4, 1, 1, 1, 1]),
    }
    x = m.masks(wins, y)
    t = m.tally(x)
    assert t["original"] == 6 and t["switched"] == 4
    assert t["restored"] == t["retained"] == 2
    assert all(t[k] == 1 for k in m.OUTCOMES)
    alt = {k: v.copy() for k, v in wins.items()}
    alt["edit"][[0, 7]] = [4, 1]
    a = m.compare(x, m.masks(alt, y))["switched"]
    assert a["letter_only"] == a["pair_only"] == 1 and a["both_donors"] == 3


def test_single_list_does_not_count_as_32_distinct_lists():
    y = np.zeros((96, 2, 16), dtype=int)
    v = y.copy()
    v[1] = 1
    rec = m.record(m.masks({"base": y, "edit": v, "block": y, "keep": v}, y))
    assert rec["both_histogram"] == {"0": 95, "32": 1}
    assert rec["front"]["both"] == rec["back"]["both"] == 16
    assert rec["per_list"]["both"][1] == 32
