import json

import pytest

from experiments.cale import pivot_deposit_report as r


def test_joint_changes_are_shared_across_the_six_orders():
    y = {str(i): float(bool(i & 4)) * 3 + float(i == 7) * 6 for i in range(1, 8)}
    assert r.shapley(y) == pytest.approx({"Q": 2, "K": 2, "V": 5})


def test_full_effect_and_matching_at_one_position_are_not_enough():
    y = dict.fromkeys(r.p.ARMS, 0.0)
    for i in range(4, 8):
        y[str(i)] = 3.0
    y.update({"55.single": 3.0, "55.omit": 2.9, "56.single": 3.0})
    t = {
        m + "." + k: {"pass": v > 0}
        for k, v in r.contrasts(y).items()
        for m in ("loss", "cue")
    }
    ctrl = dict.fromkeys(r.KEYS, True)
    ctrl["56"] = False
    verdict, sites = r.decide(t, ctrl, True, False)
    assert verdict["largest"] and verdict["relative"] and not verdict["specific"]
    assert sites["55"]["site"] and not sites["55"]["relative"]
    assert not sites["56"]["site"]
    ctrl["turn"] = False
    assert not r.decide(t, ctrl, True, False)[1]["55"]["site"]


def test_replay_query_and_nine_positions():
    d = r.main()
    assert d == json.loads((r.p.ROOT / "pivot-deposit.json").read_text())
    for v in d["cells"].values():
        for key, s in v["sites"].items():
            if s["relative"]:
                assert s["site"] and v["controls"][key]
