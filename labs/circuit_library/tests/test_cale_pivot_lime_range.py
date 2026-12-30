"""Exercise both signs, equal endpoints and exact six-term decompositions."""

import numpy as np

from experiments.cale import pivot_lime_range as r


def test_no_overshoot_assigned_to_equal_endpoints_or_backwards_changes():
    for direction in (-1, 1):
        x = np.ones(6)
        y = x + direction * np.array([0, 2, 2, 2, 2, 2])
        edit = x + direction * np.array([3, -1, 0, 1, 2, 3])
        assert r.locate(x, y, edit) == dict.fromkeys(
            ("tie", "behind", "at_switch", "between", "at_host", "past_host"), 1
        )


def test_pair_and_three_way_elements_sum_to_selected_term():
    grid = np.random.default_rng(501).normal(size=(19, 8, 3))
    vals = r.data.terms(grid[:, :, None, :])
    for o, order in r.p.ORIGINS.items():
        selected = grid[:, [r.p.MASKS.index(k) for k in order]]
        for t in ("cross", "curve"):
            pieces = r.elements(selected, t)
            np.testing.assert_allclose(
                sum(pieces.values()), vals[o][t][:, 0], atol=1e-12
            )
            assert ("023" in pieces) == (t == "curve")
    grid[:] = 0
    grid[:, r.p.MASKS.index(1), 0] = 1
    grid[:, r.p.MASKS.index(8), 1] = 2
    pieces = r.elements(grid[:, [0, 1, 2, 3, 7]], "cross")
    assert np.all(pieces["03"] > 1)
    assert not np.any(pieces["02"]) and not np.any(pieces["23"])
