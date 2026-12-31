import pytest

from experiments.cale import pivot_lovage_view as view


def test_displayed_wins_and_swaps_match_original_interventions():
    keys = ["p0", *view.p.SCORES]
    d = {
        "delta": {k: [0] * 4 for k in keys},
        "means": {k: [0] * 4 for k in view.p.PAIRS},
        "matrix": {k: [[96, 0, 0], [0] * 3, [0] * 3] for k in keys},
        "wins": [24] * 4,
        "ties": 0,
        "strata": {},
    }
    assert view.frame(d)["delta"] == d["delta"]
    d["matrix"]["d7"][0] = [95, 1, 0]
    with pytest.raises(ValueError, match="strict change"):
        view.frame(d)
    d["matrix"]["d7"][0] = [96, 0, 0]
    d["means"]["dNeedraw1"][0] = 0.01
    with pytest.raises(ValueError, match="path closure"):
        view.frame(d)
