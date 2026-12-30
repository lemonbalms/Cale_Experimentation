import pytest

from experiments.cale import pivot_mace_view as view


def test_vertex_identity_keeps_primary_mean_despite_float_roundoff():
    m = {k: [0.0] * 4 for k in view.p.PAIRS}
    m["live"][1] = 1 / 3
    m["other"][1] = 1 / 10
    m["need_joint"][1] = 7 / 30
    assert m["other"][1] != m["live"][1] - m["need_joint"][1]
    matrix = [[96, 0, 0], [0, 0, 0], [0, 0, 0]]
    row = {
        "means": m,
        "matrix": {k: matrix for k in view.p.VERTICES},
        "wins": [24] * 4,
        "ties": 0,
        "routes": {},
    }
    assert view.frame(row)["delta"]["100"] == m["other"]
    m["need_joint"][1] += 1e-5
    with pytest.raises(ValueError, match="path closure"):
        view.frame(row)


def test_all_strict_counts_must_agree_with_the_contrast():
    matrix = [[96, 0, 0], [0, 0, 0], [0, 0, 0]]
    m = {k: [0.0] * 4 for k in view.p.PAIRS}
    m["up"][-1] = -1 / 96
    with pytest.raises(ValueError, match="strict change"):
        view.frame({"means": m, "matrix": {k: matrix for k in view.p.VERTICES}})
