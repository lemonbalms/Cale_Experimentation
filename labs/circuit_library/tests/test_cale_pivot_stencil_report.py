import json

import pytest

from experiments.cale import pivot_stencil_report as r


def fixture():
    return {k: 0.0 for k in r.p.ARMS} | {
        "all": 1.0,
        "post.61.only": 0.4,
        "post.58.only": 0.05,
        "post.63.only": 0.42,
        "post.pair.only": 0.85,
        "post.pair.omit": 0.12,
        "post.tail.only": 0.99,
        "post.61.omit": 0.6,
        "post.58.omit": 0.95,
    }


def test_separate_full_drop_and_pair_interaction():
    c = r.contrasts(fixture())
    assert c["post.late_drop"] == pytest.approx(0.35)
    assert c["post.joint"] == pytest.approx(0.03)
    assert c["post.add61"] == pytest.approx(0.43)
    assert c["post.pair.drop"] == pytest.approx(0.88)
    assert c["before"] == -c["after"] == -0.85
    assert (2 * len(c) + 4 * (len(r.p.ARMS) - 1)) * 24 == 10224


def test_eligibility_dose_and_both_cues_required():
    t = {
        m + "." + k: {"pass": v > 0}
        for m in ("loss", "cue")
        for k, v in r.contrasts(fixture()).items()
    }
    ctrl = dict.fromkeys(r.p.CONTROLS, True)
    verdict, sites = r.decide(t, ctrl, True)
    assert sites["post.pair"]["relative"] and not sites["post.61"]["relative"]
    assert verdict["post.late"] and verdict["post.extra"]
    t["cue.post.pair.upper"]["pass"] = False
    assert r.decide(t, ctrl, True)[1]["post.pair"] == {
        "effect": True,
        "relative": False,
    }
    ctrl["post.pair"] = False
    verdict, sites = r.decide(t, ctrl, True)
    assert (
        not sites["post.pair"]["effect"]
        and not verdict["post.extra"]
        and verdict["post.late"]
    )
    assert not any(r.decide(t, ctrl, False)[0].values())


def test_replay_stencil_from_raw_values():
    assert r.main() == json.loads((r.p.ROOT / "pivot-stencil.json").read_text())
