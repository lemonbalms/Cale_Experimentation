import json

import numpy as np
import pytest

from experiments.cale import pivot_kernel_report as r


def scenario():
    y = dict.fromkeys(r.p.ARMS, 0.0)
    for j in r.p.SLOTS:
        for i in range(1, 16):
            y[f"{j}.{i}"] = float(bool(i & 1)) + 0.1 * bool(i & 4)
    # The backward controls are rotations around the moved head, not the native head.
    y.update(
        {"all": 2.3, "pair.only": 2.2, "axis": 2.2, "back_plus": 2.2, "back_minus": 2.2}
    )
    return y


def test_two_edge_interaction_splits_equally():
    z = r.contributions(
        [np.array([3 * (i & 1) + 2 * (i & 5 == 5), 4 * (i == 15)]) for i in range(16)]
    )
    for k, v in zip((1, 2, 4, 8), (4, 0, 1, 0), strict=True):
        assert z[k] == pytest.approx([v, 1])


def test_each_edge_needs_both_matching_rotations_and_omission():
    c = r.contrasts(scenario())
    assert 24 * (4 * (len(r.p.ARMS) - 1) + 2 * len(c)) == 12144
    tests = {
        m + "." + k: {"pass": v > 0} for m in ("loss", "cue") for k, v in c.items()
    }
    ctrl = dict.fromkeys(r.p.CONTROLS, True)
    verdict, sites = r.decide(tests, ctrl, True)
    assert (
        all(sites["61.1"].values())
        and sites["61.4"]["effect"]
        and not sites["61.4"]["largest"]
    )
    assert verdict["via"] and verdict["relative"] and verdict["equivalent"]
    tests["loss.split.back_plus"]["pass"] = False
    assert not r.decide(tests, ctrl, True)[0]["via"]
    tests["loss.split.back_plus"]["pass"] = True
    ctrl["back"] = False
    tests["cue.61.1.drop"]["pass"] = False
    verdict, sites = r.decide(tests, ctrl, True)
    assert (
        not verdict["via"] and not sites["61.1"]["effect"] and sites["63.1"]["effect"]
    )
    ctrl["63.2"] = False
    assert not r.decide(tests, ctrl, True)[1]["63.1"]["largest"]


def test_replay_all_four_inputs():
    assert r.main() == json.loads((r.p.ROOT / "pivot-kernel.json").read_text())
