import json

import pytest

from experiments.cale import pivot_parcel_report as r


def test_combined_effect_requires_both_conditional_rotations():
    y = dict.fromkeys(r.p.ARMS, 0.0)
    y.update(
        {
            "native.swap": 2.0,
            "gate": 0.8,
            "all": 0.6,
            "tail.only": 0.59,
            "pair.only": 0.4,
            "pair.omit": 0.2,
            "combined": 1.99,
            "axis": 1.99,
            "back_plus": 2.0,
            "back_minus": 2.0,
        }
    )
    terms = r.contrasts(y)
    assert terms["joint_pos"] == pytest.approx(0.6)
    assert (2 * len(terms) + 4 * (len(r.p.ARMS) - 1)) * 24 == 5424
    tests = {
        m + "." + k: {"pass": v > 0} for m in ("loss", "cue") for k, v in terms.items()
    }
    ctrl = dict.fromkeys(r.p.CONTROLS, True)
    v, sites = r.decide(tests, ctrl, True)
    assert v["retained"] and v["equivalent"] and v["via"] and v["axis_relative"]
    assert sites["tail"]["relative"] and not sites["pair"]["relative"]
    ctrl["axis"] = False
    v, _ = r.decide(tests, ctrl, True)
    assert v["retained"] and not v["via"]
    tests["cue.gate_given_tail.minus"]["pass"] = False
    assert not r.decide(tests, ctrl, True)[0]["combined"]


def test_replay_joint_transfer():
    assert r.main() == json.loads((r.p.ROOT / "pivot-parcel.json").read_text())
