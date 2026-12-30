from copy import deepcopy

import numpy as np
import pytest

from experiments.cale import pivot_dispatch_report as r


def test_signed_factorial_effects_include_interaction_and_direct_comparison():
    effects = r.contrasts(dict(zip(r.p.PATHS, (2, 1, 5, 8, 9), strict=True)))
    assert effects["route.alone.up"] == -1
    assert effects["route.after.up"] == 3
    assert effects["input.alone.up"] == 3
    assert effects["input.after.up"] == 7
    assert effects["interaction.down"] == -4
    assert effects["input_over_route.up"] == 4
    assert effects["amplification.up"] == 7
    assert effects["shared_and_gain.up"] == 1


def test_same_batch_baseline_cancels_offsets_before_averaging_shifts():
    raw = {}
    for j in (1, 2, 3):
        a = np.full((5, 17, 4, 4), j * 3)
        a[:, :, :, 2] += j * 12
        a[:, 6, :, j] += 2
        a[:, 1:, :, 0] += 400
        raw[j] = a
    assert np.all(r.response(raw, 1) == 0)
    assert np.all(r.response(raw, 6) == 12)
    assert np.all(r.response(raw, 6).sum(1) / 24 == 2)
    raw[2][:, 6, :, 1] += 3
    assert np.all(r.response(raw, 6) == 9)


def test_adverse_control_and_pilot_veto_attribution():
    data = {
        j: {"scores": np.zeros((96, 17, 4, 4)), "wins": np.zeros((96, 17, 4, 4), int)}
        for j in r.p.GROUPS
    }
    terms, rows = r.terms(data)
    assert len(terms) == 84 and len(rows["wins"]["control"]["input"]) == 96
    tests = {k: {"pass": True} for k in terms}
    assert r.verdict(True, tests)["input_larger.margin"]
    assert not any(r.verdict(False, tests).values())
    tests["input.after.up.adjusted.margin"]["pass"] = False
    v = r.verdict(True, tests)
    assert not v["input.up.margin"] and not v["input_larger.margin"]
    assert v["input.up.wins"] and v["route.up.margin"]
    tests["routed.up.margin"]["pass"] = False
    assert not r.verdict(True, tests)["route.up.margin"]


def test_eligibility_and_fail_closed_on_unpaired_pilot(tmp_path):
    check = r.gate.eligibility()
    assert check["pass"] and check["counts"] == [32] * 4 and check["ties"] == 0
    dest = tmp_path / "pivot-354check"
    dest.mkdir()
    pilot = r.p.preflight.read(r.p.ROOT / "pivot-354check/eligibility.json")
    pilot["words"].reverse()
    (dest / "eligibility.json").write_text(r.json.dumps(pilot))
    with pytest.raises(ValueError, match="pilot identity"):
        r.gate.eligibility(tmp_path)


def test_invalid_repair_and_layer_order_rejected():
    record = {
        "scores": {k: [1] * 68 for k in r.q.base.KEYS},
        "endpoints": [c * 64 for c in "abcaba"],
        "routes": [[i] for i in range(34, 40)],
    }
    r.validate_row(record)
    broken = deepcopy(record)
    broken["scores"]["top"][45] = 3
    with pytest.raises(ValueError, match="repair"):
        r.validate_row(broken)
    broken = deepcopy(record)
    broken["routes"].reverse()
    with pytest.raises(ValueError, match="routing layers"):
        r.validate_row(broken)
    record["endpoints"][2] = record["endpoints"][1]
    with pytest.raises(ValueError, match="projection"):
        r.validate_row(record)
