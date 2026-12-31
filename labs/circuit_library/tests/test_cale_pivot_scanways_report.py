"""Known recurrence-only and mixed paths with the exact repeated-measures design."""

import numpy as np

from experiments.cale import pivot_scanways_report as r


def test_history_path_and_complement_are_distinguishable():
    a = np.zeros((192, 2, 2, 2, 2))
    target = np.ones_like(a)
    counts = np.ones((8, 192))
    for expected in (16, 32):
        routes = [target.copy() if k & expected else a.copy() for k in r.ROUTES]
        z = r.recover(a, target, routes, 63, counts)
        assert z["passed"] == [k for k in range(1, 63) if k & expected]
        assert np.allclose(z["phi"], [int(1 << j == expected) for j in range(6)])
        assert z["values"]["63"]["interval"] == [1.0, 1.0]
        routes[expected][:96] = 0
        assert expected not in r.recover(a, target, routes, 60, counts)["passed"]


def test_do_not_promote_only_the_restricted_effect():
    low = np.zeros((192, 2, 2, 2, 2))
    goal = np.ones_like(low)
    routes = [goal * 0.25 if k & 16 else low for k in r.ROUTES]
    draws = np.ones((4, 192))
    assert 16 in r.recover(low, routes[60], routes, 60, draws)["passed"]
    natural = r.recover(low, goal, routes, 60, draws)
    assert 16 not in natural["passed"]
    assert natural["values"]["16"]["value"] == 0.4375


def test_tied_leaders_do_not_count_as_exact_reversals():
    low = np.zeros((192, 2, 2, 2, 2, 11))
    low[..., 3] = 36
    low[..., 5] = 5
    low[..., 6] = 1
    low[..., 8] = 1
    low[0, 0, 0, 0, 1, 7] = 1
    high = low[..., ::-1, :].copy()
    high[0, 0, 0, 0, 0, 3] = 40
    changed = high.copy()
    changed[0, 0, 0, 0, 0, 6] = 5
    report = r.choices(low, high, [low, high, changed] + [low] * 61)
    assert report["base"]["reverse"] == 1
    assert report["paths"]["1"]["matched"] == 1
    assert report["paths"]["2"]["matched"] == 0
    assert report["paths"]["2"]["ties"] == 1
