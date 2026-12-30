"""Check exact interactions, rival scores, zero doses and the two origin rules."""

import numpy as np
import pytest

from experiments.cale import pivot_lime_report as r

p, d = r.p, r.data


def grid():
    rng = np.random.default_rng(501)
    a, b = d.bf16(rng.normal(size=(2, 64, 8, 8)))
    return np.stack((a, b, d.bf16(d.bf16(d.silu(a)) * b)), -1)


def test_closure_for_both_orientations_with_direct_loop_over_terms():
    v = grid()
    got = d.terms(v)
    for o, order in p.ORIGINS.items():
        base, *single, end = [v[:, p.MASKS.index(k)] for k in order]
        a, b, val = base.transpose(2, 0, 1)
        da = sum(z[..., 0] - a for z in single)
        db = sum(z[..., 1] - b for z in single)
        ds = sum(d.silu(z[..., 0]) - d.silu(a) for z in single)
        cross = ds * db - sum(
            (d.silu(z[..., 0]) - d.silu(a)) * (z[..., 1] - b) for z in single
        )
        np.testing.assert_allclose(got[o]["cross"], cross, atol=1e-12)
        np.testing.assert_allclose(
            got[o]["curve"], (d.silu(a + da) - d.silu(a) - ds) * (b + db), atol=1e-12
        )
        np.testing.assert_allclose(
            got[o]["total"], end[..., 2] - val - sum(z[..., 2] - val for z in single)
        )
        assert np.any(got[o]["roundoff"])
    v = np.zeros_like(v)
    # Pure three-way residual polynomial, then a pure pair, no other terms.
    for power in [13, 5]:
        v[..., 2] = np.array([float((k & power) == power) for k in p.MASKS])[
            None, :, None
        ]
        out = d.terms(v)
        assert np.all(out["switch"]["total"] == 1)
        assert np.all(out["native"]["total"] == (2 if power == 13 else 1))


def test_controls_and_origin_orientation_are_applied_before_comparing_two_terms():
    scores = {"host": 10, "switch": 3}
    controls = {}
    for k in p.EDGES:
        host = k.startswith("native_")
        source = 10 if host else 3
        controls[k] = {"plus": source + 1, "minus": source - 1}
        if k != "restore":
            effect = 5 if k.endswith("curve") else 2
            scores[k] = source + (-effect if host else effect)
    ctx = {
        "controls": {k: {"matched": True} for k in p.EDGES},
        "baseline": {"eligible": True},
    }

    def get(row, k, *keys):
        val = scores[k] if row == "scores" else controls[k][keys[0]]
        return np.full((96, 4), float(val))

    rec, series = r.measure(get, ctx)
    for mode in p.ORIGINS:
        assert np.all(series[mode + "_contrast.fixed"] == 3)
        assert rec["comparisons"][mode + "_contrast"]["fixed"][
            "null_mae"
        ] == dict.fromkeys(p.NULLS, 0)
    assert np.all(series["restore.margin"] == 7)
    for bad in ("native_curve", "switch_cross"):
        ctx["controls"][bad]["matched"] = False
    rec, _ = r.measure(get, ctx)
    for mode in p.ORIGINS:
        assert not rec["comparisons"][mode + "_contrast"]["pair"]["valid"]
    assert rec["comparisons"]["restore"]["pair"]["valid"]
    ctx["baseline"]["eligible"] = False
    rec, _ = r.measure(get, ctx)
    assert not any(x["fixed"]["valid"] for x in rec["comparisons"].values())


def test_duplicate_foreign_rival_and_altered_origin_are_rejected():
    first = np.full(64, 36)
    true = np.full(64, 35)
    scores = [[1.0, 3.0, 2.0, 5.0, 0.0, 35, 33, 5.0, 3.0, 3.0]] * 64
    row = {
        "native": [s[:9] for s in scores],
        "rival": [33] * 64,
        "routes": {"g": {"scores": {"host": scores}, "controls": {}}},
    }
    d.prior.check_values(row, first, true)
    row["rival"][4] = 35
    with pytest.raises(ValueError, match="frozen rival"):
        d.prior.check_values(row, first, true)
    row["rival"][4] = 33
    scores[0][9] = 0
    with pytest.raises(ValueError, match="host scores"):
        d.prior.check_values(row, first, true)


def test_robust_requires_both_metrics_and_both_origins():
    yes = ["native_curve", "switch_curve", "native_cross", "native_contrast"]
    other = ["native_curve", "switch_curve", "switch_cross", "switch_contrast"]
    cases = {
        "case": {"fixed": {"pos": yes, "neg": []}, "margin": {"pos": other, "neg": []}}
    }
    assert r.robust(cases)["case"]["pos"] == {
        "effects": ["switch_curve", "native_curve"],
        "both": ["curve"],
    }
