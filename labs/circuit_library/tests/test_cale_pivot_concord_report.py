"""Analytical head counterexamples, exact joint answer tracking and dose gates."""

import numpy as np
import pytest

from experiments.cale import pivot_concord as p
from experiments.cale import pivot_concord_report as r
from experiments.cale import pivot_concord_verify as verify


def grid():
    effect = {
        "cut": 0,
        "near": 2,
        "six": 3,
        "sixOff": 1,
        "both": 7,
        "both7": 3,
        "both6": 4,
        "bothOff": 0,
    }
    base = {"cut": 2, "sixOff": 3, "both7": 2, "both6": 3, "bothOff": 1}
    out = {}
    for e in p.STATES:
        for q, k, v in p.CORE + (p.EXTRA if e == "restore" else ()):
            x = np.zeros((96, 8))
            peak = base.get(e, 5)
            site = v in (
                "late",
                "all",
                "no_early",
                "no_markers",
                "no_user",
                "assistant",
            )
            y = peak - q * (k == "all") * site * effect.get(e, 4)
            x[:, 0] = y
            x[:, 4] = max(y, 0)
            x[:, 5] = min(y, 0)
            out[p.arm(e, q, k, v)] = x
    return out


def test_independent_controls_fail_when_one_corner_is_unmatched():
    y = grid()
    matched = dict.fromkeys(p.MATCHES, True)
    out, d = r.measure(y, True, matched)
    assert np.all(d["back.contrast.doubleCost"] == 0)
    for k in r.PRIMARY:
        assert all(out["checks"][k][name] for name in r.GATES)
        assert out["checks"][k + "Site"]["passed"]
    assert out["checks"]["gap"]["joint"]
    assert np.all(d["gap.contrast.nonadditive"] == 0)
    for key, target in [
        (m, "near" if m == "alignedFar" else "specific") for m in p.MATCHES
    ]:
        detail, _ = r.measure(y, True, {**matched, key: False})
        assert not detail["checks"]["put"][target]
        assert detail["checks"]["back"]["repeat"]
    assert not r.measure(y, False, matched)[0]["checks"]["back"]["joint"]


def test_mismatch_or_missing_direction_cannot_be_hidden_in_the_mean():
    x = np.ones((3, 16, 32, 3))
    x[1, 4, 2, 2] = 0.951
    assert r.matching(x)["valid"]
    x[0, 0, 0, 2] = 1.051
    assert r.matching(x)["failed"] == 1
    x[-1, -1, -1, 1] = 0
    data = r.matching(x)
    assert data["missing"] == 1 and data["failed"] == 2 and data["total"] == 1536
    assert not data["valid"]


def test_coincident_total_does_not_imply_same_answer_set():
    y = grid()
    for e, items in {"cut": [1, 2], "sixOff": [2, 3], "bothOff": [1, 2, 3, 4]}.items():
        y[p.arm(e, *p.CORE[0])][items, 0] = -1
    d = r.lost_sets(y)
    assert d["weight"] == {str(i): v for i, v in enumerate([92, 0, 0, 0, 1, 1, 1, 1])}
    y[p.arm("restore", 1, "all", "all")][:3, 0] = -1
    y[p.arm("restore", 1, "all", "no_late")][0, 0] = -1
    y[p.arm("restore", 1, "all", "no_assistant")][1, 0] = -1
    b = r.lost_sets(y)["repair"]
    assert b["common"] == b["pairOnly"] == b["singleOnly"] == 1


def test_verify_native_detects_an_unexchanged_single_corruption():
    y = {k: x.tolist() for k, x in grid().items()}
    verify.identity(y)
    y[p.arm("both6", *p.CORE[0])][0][0] += 1
    with pytest.raises(ValueError, match="unexchanged"):
        verify.identity(y)


def test_equal_size_single_and_joint_costs_do_not_pass_joint_gate():
    y = grid()
    for corner in p.CORE:
        y[p.arm("bothOff", *corner)] = y[p.arm("both7", *corner)]
    checks, _ = r.measure(y, True, dict.fromkeys(p.MATCHES, True))
    assert not checks["checks"]["gap"]["joint"]
    assert not checks["checks"]["put"]["joint"]
