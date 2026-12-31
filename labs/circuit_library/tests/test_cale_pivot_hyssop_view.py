import pytest

from experiments.cale import pivot_hyssop_view as view


def test_displayed_wins_and_swaps_match_original_interventions():
    keys = ["p0", *view.p.SCORES]
    d = {
        "delta": {k: [0] * 4 for k in keys},
        "means": {k: [0] * 4 for k in [*view.p.PAIRS, *view.p.COMBOS]},
        "matrix": {k: [[96, 0, 0], [0] * 3, [0] * 3] for k in keys},
        "wins": [24] * 4,
        "ties": 0,
        "match": {},
        "paired": True,
    }
    assert view.frame(d)["delta"] == d["delta"]
    d["delta"]["dm10"][3] = 0.1
    with pytest.raises(ValueError, match="strict change"):
        view.frame(d)
    d["delta"]["dm10"][3] = 0
    d["means"]["pHigh14"][0] = 0.1
    with pytest.raises(ValueError, match="interaction closure"):
        view.frame(d)
    d["means"]["pHigh14"][0] = 0
    d["means"]["dNeed1"][0] = 0.01
    with pytest.raises(ValueError, match="path closure"):
        view.frame(d)
