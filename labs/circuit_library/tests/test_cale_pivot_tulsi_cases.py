import numpy as np

from experiments.cale import pivot_tulsi_cases as c


def test_recovery_uses_identical_lost_items_both_arms_and_whole_stems():
    good = [4, 1, 2, 4, 33, 35, 4, 2]
    bad = [1, 3, 3, 1, 35, 33, 3, 1]
    tie = [3, 3, 3, 3, 33, 35, 3, 3]
    rows = []
    for n in range(16):
        base = {k: bad if n < 12 else good for k in c.p.SCORES}
        base["p23"] = good if n < 8 or n >= 12 else tie
        base["p14"] = good if n < 4 or n >= 12 else bad
        base["d7"] = good
        rows.append((n // 8, good, 1, base))
    draws = np.array([[2, 0], [0, 2], [1, 1]])
    r = c.score(rows, draws)
    assert r["totals"]["losses"] == 12 and r["transitions"]["d7"]["wins"] == 16
    assert r["overlap"] == 4 and r["pass"]
    assert r["stems"]["any_loss"] == 2
    assert r["rates"]["14"]["draws"] == 3
    assert r["rates"]["14"]["ci"][0] < 0.04
    rows[-1][-1]["p23"] = bad
    assert not c.score(rows, draws)["pass"]


def test_empty_bootstrap_recoveries_are_missing_not_zero():
    z = np.zeros(7)
    assert c.interval(z, z) == {"draws": 0, "ci": None}
