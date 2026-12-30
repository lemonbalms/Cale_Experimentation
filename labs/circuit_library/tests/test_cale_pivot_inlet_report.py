import json

import numpy as np

from experiments.cale import pivot_inlet_report as r


def test_interaction_and_separate_channels():
    y = dict.fromkeys(r.p.ARMS, 0.0)
    y.update(
        {
            "native.swap": 4.0,
            "core.move": 3.0,
            "core.axis": 2.8,
            "gate.move": 0.75,
            "gate.axis": 0.6,
            "core.turn_minus": 0.25,
            "core.back_plus": 3.0,
        }
    )
    t = r.contrasts(y, "loss", {"JE": y})
    assert t["interaction_pos"] == 0.25 and t["core.stronger"] == 2.25
    assert t["core.turn_minus"] == 2.75 and t["core.JE"] == 0
    assert abs(t["core.larger_axis"] - 2.2) < 1e-10


def test_source_geometry_is_required_for_mediation_not_delivery():
    gates = {"input": True, "axis": False, "baseline": True}
    terms = {
        m + ".core." + k: {"pass": True}
        for m in ("loss", "cue")
        for k in ("whole", "turn_plus", "turn_minus", "toward_pos", "excess_pos")
    }
    verdict = r.verdict(terms, "core", gates, gates, False, True)
    assert verdict["delivery"] and not verdict["via"] and not verdict["dominant"]


def test_both_endpoints_oriented_toward_donor():
    def values(_, k):
        if k == "input":
            return np.tile(np.eye(3), (96, 2, 1, 1))
        if k == "turns":
            return np.tile(np.eye(3), (96, 2, 2, 1, 1))
        return np.tile([[4, -2, 0, 0], [9, 3, 0, 0]], (96, 1, 1))

    assert r.diagnose(values)["gate"]["signed"][0] == [2, 3]


def test_replay_both_input_interventions():
    d = r.main()
    assert d == json.loads((r.p.ROOT / "pivot-inlet.json").read_text())
    for c in d["cells"].values():
        for record in c["sources"].values():
            if record["verdict"]["dominant"]:
                assert record["verdict"]["via"] and all(record["gates"].values())
