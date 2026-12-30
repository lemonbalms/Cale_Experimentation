import json

import numpy as np
import pytest

from experiments.cale import pivot_valve_report as r


def fixture(name, scale):
    y = {"base": 200}
    sign = 1 if name.endswith("insert") else -1
    for label in r.p.EDITS:
        start = 20 if label == "swap" else 200
        y[label + ".0"] = start
        y[label + ".1"] = start - sign * scale * (8 if label == "swap" else 5)
        strength = {"native": 3, "plus": 1, "minus": -1, "swap": -3, "equal": 0}[label]
        for slot in r.p.READERS:
            y[f"{label}.2{slot}"] = 200 - sign * scale * (10 + strength)
            y[f"{label}.4{slot}"] = 200 - sign * scale * (10 - strength)
    return {
        "scores": {
            k: {m: np.full((96, 2), v) for m in ("lead", "diff")} for k, v in y.items()
        },
        **{
            k: {label: np.zeros((96, 2)) for label in r.p.EDITS}
            for k in ("pre", "after", "gain")
        },
    }


@pytest.mark.parametrize("name", r.m.ARMS)
def test_swapped_streams_are_distinct_from_moving_the_whole_baseline(name):
    terms = r.contrasts(fixture(name, 1), fixture(name, 0), name)

    def get(k):
        return terms[name + "." + k + ".margin"][0]

    assert (get("reverse.1.lead.native") == 6).all()
    assert (get("reverse.4.diff.swap") == 6).all()
    assert (get("direct.cue.native") == 3).all()
    assert (get("direct.lead.native") == 3).all()
    assert (get("control.1.lead.minus") == 4).all()
    assert (get("cue.4.plus") == 8).all()
    assert (get("equal.1.diff.upper") == r.p.prev.BAND).all()


def test_reject_changes_in_an_unedited_channel_and_incorrect_control_dose():
    gain = {k: np.ones((64, 4)) for k in r.p.EDITS}
    r.gains(gain)
    gain["equal"][12, 2] = 0.75
    with pytest.raises(ValueError, match="off-target"):
        r.gains(gain)
    with pytest.raises(ValueError, match="dose"):
        r.parameters(
            {"swap": [1, 1], "equal": [0.5, 1], "plus": [1, 0.04], "minus": [1, 0]}
        )


def test_replay_entire_report_and_reject_corrupt_native_baseline():
    root = r.p.ROOT
    report = json.loads((root / "pivot-valve.json").read_text())
    assert report == r.main() and report["tests"] == 976
    for k, cell in report["cells"].items():
        if k.endswith("last"):
            assert len(cell["comparisons"]) == 236 and len(cell["strict"]) == 8
            for x in cell["tests"].values():
                if x["path"]:
                    assert (
                        x["pre"]
                        and x["gain"]
                        and x["eligible"]
                        and x["after"]
                        and x["reverse"]
                    )
    row = json.loads((root / "pivot-398/valve-0.json").read_text())["rows"][0]
    r.validate(row)
    row["arms"]["1.restore"]["scores"]["base"]["letters"][0][1] += 3
    with pytest.raises(ValueError, match="native baseline"):
        r.validate(row)
