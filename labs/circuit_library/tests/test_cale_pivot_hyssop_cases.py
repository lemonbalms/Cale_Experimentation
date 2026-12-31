import numpy as np

from experiments.cale import pivot_hyssop_cases as c


def test_recovery_uses_identical_lost_items_both_arms_and_whole_stems():
    good = [4, 1, 2, 4, 33, 35, 4, 2]
    bad = [1, 3, 3, 1, 35, 33, 3, 1]
    tie = [3, 3, 3, 3, 33, 35, 3, 3]
    rows = []
    for n in range(16):
        base = {k: bad if n < 12 else good for k in c.p.SCORES}
        base["dm6"] = good if n < 8 or n >= 12 else tie
        base["dm9"] = good if n < 4 or n >= 12 else bad
        rows.append((n // 8, good, 1, base))
    draws = np.array([[2, 0], [0, 2], [1, 1]])
    r = c.score(rows, draws)
    assert r["overlap"] == 4 and r["pass"]
    assert r["stems"]["any_loss"] == 2
    assert r["rates"]["14"]["draws"] == 3
    assert r["rates"]["14"]["ci"][0] < 0.04
    rows[-1][-1]["dm6"] = bad
    assert not c.score(rows, draws)["pass"]


def test_empty_bootstrap_recoveries_are_missing_not_zero():
    z = np.zeros(7)
    assert c.interval(z, z) == {"draws": 0, "ci": None}
