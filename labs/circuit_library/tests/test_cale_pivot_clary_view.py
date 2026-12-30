import pytest

from experiments.cale import pivot_clary_view as view


def test_each_control_and_each_lost_answer_must_reconcile():
    keys = ["0000", *view.p.SCORES]
    d = {
        "delta": {k: [0] * 7 for k in keys},
        "means": {k: [0] * 7 for k in view.p.PAIRS},
        "losses": {k: [0] * 4 for k in keys},
        "matrix": {k: [[96, 0, 0], [0] * 3, [0] * 3] for k in keys},
        "wins": [24] * 4,
        "ties": 0,
        "routes": {},
    }
    assert view.frame(d)["delta"] == d["delta"]
    d["losses"]["0111"][1] = 1
    with pytest.raises(ValueError, match="strict change"):
        view.frame(d)
    d["losses"]["0111"][1] = 0
    d["means"]["38weight"][0] = 1e-3
    with pytest.raises(ValueError, match="path closure"):
        view.frame(d)
