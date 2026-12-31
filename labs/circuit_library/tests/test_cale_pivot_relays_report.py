"""Known outcomes, leakage, orientation and corruption checks for the role swaps."""

import numpy as np
import pytest

from experiments.cale import pivot_relays_report as r
from experiments.cale import pivot_relays_verify as v

p = r.p


def toy():
    y = np.zeros((2, len(p.ARMS), 192, 2, 2, 13))
    y[..., 0] = y[..., 5] = 15
    y[..., 6] = 10
    y[..., 3] = 36
    y[..., 4] = 37
    y[..., 8] = 1
    for i, key in enumerate(p.ARMS):
        moved = (i < 16 and i % 2) or key.endswith((".mean", ".axis", ".sum"))
        for s in range(2):
            y[s, i, ..., 9] = 8 * int(bool(s) ^ bool(moved))
            y[s, i, ..., 1] = 7 * int(bool(s) ^ bool(i < 16 and (i & 4)))
    # Give m3 a small near effect to define the within-joint recovery.
    for s in range(2):
        y[s, 3, ..., 1] = 1 + 5 * s
    return y, np.tile([2.0, 1.0, 1.0], (2, 192, 2, 2, 1)), np.ones((4, 192))


def test_where_versus_what_and_side_specific_failures():
    y, g, w = toy()
    c = r.cell(y, g, w)
    assert c["eligible"]
    for k in (
        "joint",
        "selective",
        "joint.m1",
        "tail.m1",
        "word.far.mean",
        "joint.same.axis",
    ):
        assert c["pass"][k], k
    assert not c["pass"]["joint.m2"] and not c["pass"]["tail.m2"]
    for s in c["sides"]:
        assert s["metrics"]["U-C"]["tail"]["phi"] == pytest.approx([1, 0, 0, 0])
        assert s["metrics"]["gold-U"]["word"]["values"]["~m3"]["value"] == 0
        assert s["metrics"]["gold-near"]["word"]["values"]["m3"]["value"] < 0.5
    y[1, p.ARMS.index("far.swap")] = y[1, p.ARMS.index("far.mean")]
    y[0, 1, :96] = y[0, 0, :96]
    c = r.cell(y, g, w)
    assert not c["pass"]["joint.m1"]
    assert c["sides"][0]["pass"]["word.far.mean"]
    assert not c["pass"]["word.far.mean"]
    assert c["pass"]["word.same.mean"]


def test_direction_certificate_rejects_asymmetry_and_inconsistent_norm():
    g = np.tile([2.0, 1.0, 1.0], (64, 2, 64, 1))
    v.check_projection(g)
    for bad in ([2.0, -1.0, 1.0], [2.0, 1.0, 0.5], [1.0, 0.0, 1.0]):
        z = g.copy()
        z[0, 0, 0] = bad
        with pytest.raises((ValueError, RuntimeError, AssertionError)):
            v.check_projection(z)
    g[:2, 0, 0, 0] = 4
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        v.check_projection(g)


def test_exact_sign_is_grouped_and_corrected():
    a = np.r_[np.ones(10), np.zeros(86)]
    assert r.sign(np.tile(a, 2))["pass"]
    assert not r.sign(np.r_[a, np.zeros(96)])["pass"]
    assert not r.sign(np.tile(np.r_[np.ones(9), np.zeros(87)], 2))["pass"]


def test_rank_and_sum_checks_reject_tampering():
    ids = np.tile([36, 37, 38], (64, 1))
    y = np.zeros((len(p.ARMS), 64, 13))
    y[..., 0] = y[..., 5] = 2
    y[..., 1] = y[..., 6] = y[..., 8] = 1
    y[..., 3:5] = [36, 37]
    row = {"scores": y, "ids": ids.tolist(), "nativeHash": "c" * 64}
    v.validate_scores(row, ids)
    for idx, k in ((2, 10), (p.ARMS.index("same.sum"), 9)):
        z = y.copy()
        z[idx, 1, k] = 5 if k == 10 else 0.5
        with pytest.raises((ValueError, RuntimeError, AssertionError)):
            v.validate_scores({**row, "scores": z}, ids)
