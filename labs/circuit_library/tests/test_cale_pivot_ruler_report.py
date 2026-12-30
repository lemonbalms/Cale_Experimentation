import json

import numpy as np
import pytest

from experiments.cale import pivot_ruler_report as r


def test_positive_dose_and_equivalence_need_both_questions():
    y = {k: np.full(96, r.p.SWEEP.get(k, 1)) for k in r.p.ARMS}
    y["both"] = y["length"] = y["clip"] = y["foreign"] = y["fixed"] = y["half"]
    v = r.contrasts(y, 1)
    assert np.allclose(v["equal.curve.low.pos"], 0.05)
    assert np.allclose(v["interaction.pos"], 0)
    assert np.allclose(v["step.large.pos"], 0.25)
    t = {
        q + "." + k: {"pass": a.min() > 0}
        for q in ("loss", "cue")
        for k, a in v.items()
    }
    assert all(r.verdict(t, True, True, True).values())
    assert not r.verdict(t, True, True, False)["foreign"]
    assert r.verdict(t, True, True, False)["constant"]
    t["cue.lower.minus.pos"]["pass"] = False
    assert not r.verdict(t, True, True, True)["gradient"]


def test_opposite_wording_inverts_transfer_but_not_the_sweep():
    y = {k: np.full(96, r.p.SWEEP.get(k, 1)) for k in r.p.ARMS}
    y["foreign"] = y["large"]
    v = r.contrasts(y, -1)
    assert np.allclose(v["foreign.pos"], 0.5)
    assert np.allclose(v["step.large.pos"], 0.25)
    assert np.allclose(v["error.foreign.pos"], 0.5)


def test_reject_bad_native_and_reproduce_axes():
    root = r.p.ROOT
    rows = json.loads((root / "pivot-403/ruler-0.json").read_text())["rows"]
    r.validate(rows[0], 0)
    rows[0]["measure"]["native"][1][0] += 1
    with pytest.raises(ValueError, match="native length"):
        r.validate(rows[0], 0)
    d = r.main()
    assert d == json.loads((root / "pivot-ruler.json").read_text())
    for axis in d["axes"].values():
        assert np.isclose(np.linalg.norm(axis), 1)
    assert set(d["axes"]) == set(r.p.PANELS)
    for v in d["cells"].values():
        assert v["values"]["J.loss"]["zero"] == 0 and len(v["strict"]) == 56
