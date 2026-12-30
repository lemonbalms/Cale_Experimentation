"""Reject directional disagreement, missing panels and averaged-away failures."""

import pytest
from test_cale_pivot_guava_pipeline import fixture

from experiments.cale import pivot_guava_summary as s


def test_both_axes_require_same_sign_on_addition_and_deletion():
    t = {direction: dict.fromkeys(s.p.EFFECTS, 0) for direction in ("pos", "neg")}
    t["neg"].update(
        solo0=8, omit0=8, solo1=8, solo2=8, omit2=7, dot=8, energy=8, drop_energy=8
    )
    t["pos"].update(omit1=8, drop_dot=8, solo0_vs_1=8)
    z = s.paths(t)
    assert z["stream0"] == z["energy"] == "neg"
    assert all(z[k] is None for k in ("stream1", "stream2", "direct", "dot"))
    assert z["order"] == {"solo0_vs_1": "pos"}
    t["pos"]["solo0"] = 8
    with pytest.raises(ValueError, match="conflicting"):
        s.paths(t)


def test_separate_panels_and_missing_denominator():
    ok = {"relative": 0.2, "sign": 0.85, "exact": 20, "pass": True}
    low = {**ok, "relative": 0.20001, "pass": False}
    missing = {**low, "relative": None}
    result = s.quality([ok, ok, ok, low, ok, missing])
    assert result["passed_both"] == 1 and result["paired_conditions"] == 3
    assert result["zero_norm"] == 1 and result["worst_relative"] == 0.20001
    assert result["exact"] == 120 and result["evaluated"] == 2304
    with pytest.raises(ValueError, match="paired panels"):
        s.quality([ok])
    with pytest.raises(ValueError, match="quality gate"):
        s.quality([ok, {**low, "pass": True}])


def test_inventory_separates_direct_and_differenced_forecasts(monkeypatch):
    d = fixture(monkeypatch)
    monkeypatch.setattr(s.p, "spec", lambda: {"seed": 521})
    d["spec"] = s.p.spec()
    result = s.summarize(d)
    assert result["endpoints"]["signals"]["live"]["cache"]["exact"] == 49152
    assert result["differences"]["signals"]["live"]["cache"]["exact"] == 73728
    assert result["paths"]["C.c129.raw.cue.interaction"]["stream2"] == "pos"
    assert result["paths"]["D.c116.raw.last.own"]["stream2"] is None
    assert result["endpoints"]["paired_error"]["rounded_vs_cache.live"] == {"pos": 64}
