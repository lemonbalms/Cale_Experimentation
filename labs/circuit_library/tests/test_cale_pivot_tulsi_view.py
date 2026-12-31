import pytest

from experiments.cale import pivot_tulsi_view as view


def test_displayed_wins_and_swaps_match_original_interventions():
    keys = ["p0", *view.p.SCORES]
    d = {
        "delta": {k: [0] * 4 for k in keys},
        "means": {k: [0] * 4 for k in view.p.PAIRS},
        "matrix": {k: [[96, 0, 0], [0] * 3, [0] * 3] for k in keys},
        "wins": [24] * 4,
        "ties": 0,
        "match": {},
        "weights": {},
        "paired": True,
    }
    assert view.frame(d)["delta"] == d["delta"]
    d["matrix"]["p7"][0] = [95, 1, 0]
    with pytest.raises(ValueError, match="strict change"):
        view.frame(d)
    d["matrix"]["p7"][0] = [96, 0, 0]
    d["means"]["dNeed14"][0] = 0.01
    with pytest.raises(ValueError, match="path closure"):
        view.frame(d)
