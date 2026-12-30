import json

import numpy as np
import pytest

from experiments.cale import pivot_twin_report as r


def test_difference_and_direction_are_tested_against_distinct_parents():
    vals = {
        k: np.full(96, v)
        for k, v in zip(("whole", *r.p.EDITS), (10, 4, 6, 1, 5, 3, -3), strict=True)
    }
    z = r.compare(vals)
    assert (z["positive.pos"] == 7).all()
    assert (z["negative.pos"] == 13).all()
    assert (z["shape.neg"] == 4).all()
    assert (z["split.pos"] == 2).all()
    assert (z["equal.direction.pos"] == 1.05).all()


def test_both_directions_and_specificity_required():
    x = {k: np.ones(96) for k in ("whole", *r.p.EDITS)}
    tests = {
        w + "." + m + "." + k: {"pass": True}
        for w in r.old.FORMS
        for m in r.old.METRICS
        for k in r.compare(x)
    }

    def get(valid=True):
        return r.adjudicate(tests, {"consistent": True}, valid)

    assert get()["confirmed"]
    assert not get(False)["confirmed"]
    tests["Answer.cue.negative.pos"]["pass"] = False
    assert not get()["confirmed"]
    assert get()["loss"]["whole"]


def test_reject_inconsistent_controls_missing_arm_and_unmatched_projection():
    root = r.p.ROOT
    rows = json.loads((root / "pivot-402/twin-0.json").read_text())["rows"]
    r.validate(rows[0], rows[2])
    if r.p.SITE == "head":
        edited = dict(rows[0], control=rows[2]["control"])
        with pytest.raises(ValueError, match="replicated control geometry"):
            r.validate(edited, rows[2])
        scores = rows[0]["scores"].copy()
        scores["positive.swap"] = scores["negative.swap"]
        with pytest.raises(ValueError, match="replicated control scores"):
            r.validate(dict(rows[0], scores=scores), rows[2])
    rows[2]["split"][0][0] += 1
    with pytest.raises(ValueError, match="reciprocity"):
        r.validate(rows[0], rows[2])
    rows[0]["scores"].pop("center.clean")
    with pytest.raises(ValueError, match="extra interventions"):
        r.validate(rows[0], rows[2])


def test_recompute_replication_and_new_tests():
    d = r.main()
    assert d == json.loads((r.p.ROOT / "pivot-twin.json").read_text())
    for row in d["cells"].values():
        assert len(row["tests"]) == 302 and len(row["additional"]["tests"]) == 208
        if row["additional"]["verdict"]["confirmed"]:
            assert row["verdict"][r.p.SITE]["consistent"]
            assert row["additional"]["eligible_and_dose"]
