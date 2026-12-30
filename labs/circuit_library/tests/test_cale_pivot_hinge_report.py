import json

import numpy as np
import pytest

from experiments.cale import pivot_hinge_report as r


def test_necessity_sufficiency_and_specificity_do_not_collapse():
    def val(x):
        return np.full(96, x, dtype=float)

    q = {k: val(v) for k, v in zip(r.p.EDITS, [1, 0, 1, 1, 0, 0.94], strict=True)}
    y = dict.fromkeys(r.p.SCOPES, q)
    x = r.contrasts(y, y)
    assert len(x) == 50 and len(r.contrasts(y, None)) == 46
    assert not x["full.selective.pos"].any()
    tests = {
        m + "." + k: {"pass": v.min() > 0} for m in r.METRICS for k, v in x.items()
    }
    d = r.decide(tests, "full", True, True)
    assert d["relative"] and d["effect"] and d["clean"]
    assert not d["equivalent"] and not d["selective"]
    tests["cue.full.minus.pos"]["pass"] = False
    assert not r.decide(tests, "full", True, True)["effect"]
    assert not r.decide(tests, "last", False, True)["effect"]


def test_strict_wins_use_the_family_of_the_current_protocol():
    native = np.ones(18, dtype=bool)
    edited = ~native
    ruler = r.prev.sign_tests(native, edited, family=r.p.prev.FAMILY)
    hinge = r.prev.sign_tests(native, edited, family=r.p.FAMILY)
    assert ruler["pos"]["p"] == hinge["pos"]["p"] == 2**-18
    assert ruler["pos"]["pass"] and not hinge["pos"]["pass"]


def test_two_control_signs_and_norm_are_required():
    a = {"plus": [1.0, 0.0], "minus": [1.0, 0.0]}
    assert r.matched(a)
    assert not r.matched({**a, "minus": [1.0, 0.07]})
    assert not r.matched({**a, "plus": [1.08, 0.01]})


def test_replay_independent_patch_and_detect_bad_energy():
    root = r.p.ROOT
    row = json.loads((root / "pivot-404/hinge-0.json").read_text())["rows"][0]
    r.validate(row, 0)
    row["projection"][0][1] += row["projection"][0][0] + 1
    with pytest.raises(ValueError, match="energy"):
        r.validate(row, 0)
    result = r.main()
    assert result == json.loads((root / "pivot-hinge.json").read_text())
    assert len(result["cells"]) == 24
    for v in result["cells"].values():
        for scope in r.p.SCOPES:
            assert v["means"]["loss"][scope]["all"] == 0
            if v["verdict"][scope]["relative"]:
                assert v["valid"] and v["verdict"][scope]["effect"]
