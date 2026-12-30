"""Guard signed readings, scalar equality, source offsets and failure propagation."""

import numpy as np
import pytest

from experiments.cale import pivot_pear_report as r

p, d = r.p, r.data


def test_scores_keep_pair_orientation_when_the_target_changes():
    raw = np.array(
        [[4, 6, 10, 2, 5, 34, 33, 10, 6, 4], [8, 9, 5, 4, 5, 33, 32, 9, 8, 5]], float
    )
    assert d.metrics(raw, np.array([33, 32])).tolist() == [
        [6, -4, 2, -4, 0],
        [-3, -5, 3, -1, 0],
    ]
    assert np.array_equal(
        d.metrics(raw, np.array([34, 33]))[:, :2], [[6, -4], [-3, -5]]
    )


def test_scalar_check_catches_reversed_or_unclamped_values_and_zero_group():
    grid = np.zeros((64, 8, 2, 3))
    grid[:, 0, 0, 2] = 4
    z = {
        k: np.full(64, v, dtype=float)
        for k, v in {
            "host": 4,
            "switch": 0,
            "sw_drop": 6,
            "sw_reverse": -6,
            "sw_clip": 4,
            "nt_drop": 10,
            "nt_reverse": -2,
            "nt_clip": 4,
            "q25": 1,
            "q50": 2,
            "q75": 3,
            "restore": 4,
        }.items()
    }
    terms = {k: {"curve": np.full((64, 2), -6)} for k in ("switch", "native")}
    assert d.check_scalars(grid, terms, 0, "curve", {"scalar": z})["q75"][0] == 3
    z["sw_clip"][5] = 6
    with pytest.raises(ValueError, match="scalar sw_clip"):
        d.check_scalars(grid, terms, 0, "curve", {"scalar": z})
    base = np.zeros((96, 2))
    a = np.ones_like(base)
    assert d.mirror(base, a, -a)["matched"]
    a[1::3, 0] = 0
    assert not d.mirror(base, a, -a)["matched"]


def test_mismatched_controls_and_large_remaining_projection_withhold_weight_claim():
    mat = {
        "ideal": 1,
        "original": 1,
        "remaining": 0.04,
        "gram": [[1, 0, 0], [0, 1, -1], [0, -1, 1]],
    }
    assert d.weight(mat)["valid"]
    assert not d.weight({**mat, "remaining": 0.06})["valid"]
    assert not d.weight({**mat, "gram": np.eye(3) * 0.7})["valid"]
    assert not d.weight({**mat, "gram": [[1, 0.8, 0], [0.8, 1, 0], [0, 0, 1]]})["valid"]


def test_matrix_specific_baselines_cancel_even_for_large_offsets():
    values = dict.fromkeys(d.NAMES, 0.0)
    for mat, offset, effect in zip(
        p.MATRICES, [0, 24, -12, 7], [10, 1, 9, 10], strict=True
    ):
        for k in ("host", "switch"):
            values[p.arm(mat, k, "live")] = offset + (effect if k == "host" else 0)
        for k in p.FOCUS:
            start = values[p.arm(mat, p.start(k), "live")]
            for t, portion in zip(p.ARCS, (0.5, 0.8, 1), strict=True):
                values[p.arm(mat, k, t)] = start + portion * effect
    controls = {k: dict.fromkeys(p.NULLS, values[v]) for k, v in p.DIRECT.items()}
    ctx = {
        "controls": {k: {"matched": True} for k in p.DIRECT},
        "reflection": {"sw": {"matched": False}, "nt": {"matched": True}},
    }
    x, null, ok = r.delta(values, controls, ctx, {"valid": True})
    assert x["loss_sw_drop_live"] == 9 and x["loss_nt_drop_live"] == 9
    assert x["loss_restore_gate"] == pytest.approx(1.8)
    assert null["loss_restore_live"] == {"plus": 1, "minus": 0}
    assert ok["nt_vs_reverse"] and not ok["sw_vs_reverse"]
    ctx["controls"]["edit_sw_drop_scale"]["matched"] = False
    _, _, ok = r.delta(values, controls, ctx, {"valid": True})
    assert not ok["loss_sw_drop_gate"] and ok["loss_sw_drop_live"]
    _, _, ok = r.delta(values, controls, ctx, {"valid": False})
    assert not any(ok[k] for k in p.LOSSES) and ok["restore"]
