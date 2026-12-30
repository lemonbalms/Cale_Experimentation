import numpy as np
import pytest

from experiments.cale import pivot_midpoint_report as r


def dummy():
    return {k: np.zeros((96, 17, 2, 2)) for k in ("own", "donor", "pair", "own_gap")}


def test_opposite_roles_and_score_definitions_are_separate():
    x = dummy()
    for k, v in {
        "clean": 5,
        "pair.mid": 8,
        "pair.delta": 1,
        "pair.zero": 3,
        "pair.swap": 10,
        "other.mid": 7,
        "other.delta": 4,
        "other.zero": 5,
        "turn": 6,
    }.items():
        x["pair"][:, r.p.I[k], 0, 1] = v
    for k, v in {
        "clean": 7,
        "pair.mid": 3,
        "pair.delta": 10,
        "pair.zero": 9,
        "other.mid": 8,
        "other.zero": 9,
    }.items():
        x["own_gap"][:, r.p.I[k], 0, 1] = v
    x["own_gap"][:, -1, 0, 1] = 5
    x["pair"][:, r.p.I["pair.mid"], 0, 0] = 2
    t = r.terms(x)
    assert len(t) == 204
    for k, v in {
        "pair.mid_clean": 3,
        "pair.zero_delta": 2,
        "pair.swap_mid": 2,
        "pair.mid_zero": 5,
        "pair.clean_delta": 4,
        "pair.zero_mid": 6,
        "pair.delta_clean": 3,
        "pair.zero_clean": 2,
        "pair.zero_natural": 4,
        "pair.over.mid_clean": 1,
        "pair.over.zero_mid": 5,
        "turn": 1,
        "pair.interaction": 1,
        "pair.opposite": -1,
        "cue.mid_clean": 1,
    }.items():
        assert np.all(t[k + ".0.margin"][0] == v)
        assert not np.any(t[k + ".1.margin"][0]) and not np.any(t[k + ".0.wins"][0])


def test_either_cue_direction_or_control_can_fail_independently():
    gate = {"natural": [{"pass": True}]}
    geom = {k: {"missing": [0, 0]} for k in r.p.BLOCKS}
    geom["controls"] = {"bad": [0, 0]}
    tests = {k: {"pass": True} for k in r.terms(dummy())}

    def score():
        return r.verdict(gate, geom, tests)

    assert score()["pair.joint.margin"]
    tests["pair.over.mid_zero.1.margin"]["pass"] = False
    assert score()["pair.penalty.margin"] and not score()["pair.joint.margin"]
    assert score()["pair.joint.wins"]
    geom["controls"]["bad"][1] = 1
    assert not score()["pair.signed.wins"] and score()["h18.signed.wins"]
    geom["controls"]["bad"][1] = 0
    geom["pair"]["missing"][0] = 1
    assert not score()["cue.signed.margin"] and score()["pair.signed.margin"]
    gate["natural"][0]["pass"] = False
    assert not any(score().values())


def test_geometry_audits_applied_turns_and_all_slots():
    side = np.broadcast_to([1, 1, 0, 4, 1], (2, 2, 2, 2, 5)).copy()
    row = {
        "reads": [[i, np.broadcast_to([0, 1, 0], (16, 2, 2, 3))] for i in r.p.LAYERS],
        "controls": side,
        "layout": side[1, ..., :2].copy(),
        "turn_distance": np.ones((2, 2, 2)),
        "precision": {k: [0, 1, len(ids) * 512] for k, ids in r.p.BLOCKS.items()},
        "projection": {
            k: np.broadcast_to([2, 1, 1, 2, 1, 1, 1, 0.09], (2, 2, 8)).copy()
            for k in r.p.BLOCKS
        },
    }
    assert r.geometry([row] * 96)["pair"]["near_linear"]
    row["projection"]["pair"][1, 1, -1] = 0.1
    assert not r.geometry([row] * 96)["pair"]["near_linear"]
    row["layout"][1, 1, 1, 1] = 8
    with pytest.raises(ValueError, match="control readback"):
        r.geometry([row] * 96)
