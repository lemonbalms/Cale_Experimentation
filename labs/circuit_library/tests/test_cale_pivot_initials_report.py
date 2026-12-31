"""Regression tests with known transfer and intentionally corrupted arrays."""

import numpy as np
import pytest

from experiments.cale import pivot_initials_report as r
from experiments.cale import pivot_initials_verify as v

p = r.p


def artificial():
    # All recipients favor the initial of the coding adjective over the other.
    y = np.zeros((8, 2, len(p.ARMS), 192, 2, 2, 13))
    y[..., 0] = y[..., 5] = 18
    y[..., 6] = 10
    y[..., 3] = 36
    y[..., 4] = 37
    y[..., 8] = 1
    for i, k in enumerate(p.ARMS):
        send = k in ("word2", "word8", "late", "axis", "mean")
        for s in (0, 1):
            y[:, s, i, ..., 9 + int(send ^ (s == 1))] = 6
    return y, np.tile([2.0, 1.0, 1.0], (8, 192, 2, 2, 1))


def test_gate_distinguishes_direction_from_the_complement():
    y, d = artificial()
    draws = np.ones((4, 192))
    doc = r.summarize(y, d, draws)
    assert doc["results"]["tests"] == 1808
    for c in doc["cells"]:
        assert c["pass"]["accuracy"] and c["pass"]["positive"]
        assert c["pass"]["reuse"]
        keys = c["pass"]["common"]
        assert "word8" in keys and "~word16" in keys and "word16" not in keys
        assert "specific" in keys and "late" in keys
        for s in c["paths"]:
            assert s["values"]["word2"]["value"] == 1
            assert s["values"]["~word2"]["value"] == 0
            assert s["values"]["mean"]["interval"] is None
        assert c["projection"]["fraction"] == 0.5
    # One direction with one block completely lost must defeat generalization.
    y[0, 0, p.ARMS.index("word8"), :96] = y[0, 0, 0, :96]
    y[0, 0, p.ARMS.index("mean"), :96] = y[0, 0, 0, :96]
    c = r.cell(y[0], d[0], draws)
    assert "word8" not in c["pass"]["common"] and not c["pass"]["reuse"]


def test_cannot_label_a_tie_as_a_fixed_missing_initial():
    a = artificial()[0][0, 0, 0].copy()
    b = a.copy()
    a[:3, 0, 0, 3] = ord("U") - 33
    a[:3, 0, 0, 5] = 24
    a[:3, 0, 0, 7] = 1
    a[0, 0, 0, 6] = 24
    b[1, 0, 0, 3] = ord("C") - 33
    b[1, 0, 0, 5] = 24
    b[1, 0, 0, 7] = 1
    z = r.choice(a, b, a)
    assert z["ties"] == 1 and z["U"] == [2, 2, 0, 0, 2]
    assert z["goalChanges"] == 2 and z["matched"] == 0
    z = r.choice(a, b, b)
    assert z["matched"] == 2 and z["C"] == [1, 0, 1, 1, 1]


def test_direction_seal_detects_wrong_partner_or_sign():
    rng = np.random.default_rng(738)
    basis = rng.normal(size=(32, 2, 8192))
    flat = basis.reshape(32, -1)
    d = (flat**2).sum(1)
    rows = []
    for i in range(32):
        amp = (flat[i] @ flat[31 - i]) / np.sqrt(d[31 - i])
        row = {"geometry": [[d[i], amp, d[i] - amp**2]] * 64}
        rows.extend([row, row])
    v.geometry(rows, basis)
    basis[0] *= -1
    with pytest.raises(ValueError, match="donor identity"):
        v.geometry(rows, basis)
    with pytest.raises(ValueError, match="donor identity"):
        v.geometry(rows, np.roll(basis, 2, 0))


def test_authenticates_all_scores_and_candidates():
    data = np.zeros((len(p.ARMS), 64, 13))
    data[..., 0] = data[..., 5] = 11
    data[..., 4] = 37
    data[..., 3] = 36
    data[..., 6] = 7
    data[..., 8] = 1
    ids = np.tile([36, 38, 39], (64, 1))
    row = {"scores": data, "nativeHash": "d" * 64, "ids": ids.tolist()}
    v.scores(row, ids)
    data[2, 1, 9] = 8
    with pytest.raises(ValueError, match="bound fixed rivals"):
        v.scores(row, ids)
    data[2, 1, 9] = 0
    ids[:, 1] = ord("A") - 33
    row["ids"] = ids.tolist()
    with pytest.raises(ValueError, match="disjoint controls"):
        v.scores(row, ids)


def test_each_raw_coordinate_is_routed_once():
    x = np.arange(3 * 64 * 64).reshape(3, 64, 1, 64, 1)
    q = v.arrange(x)
    for j, row, offset in np.ndindex(3, 64, 64):
        c, n, s = p.ROWS[row]
        b, k, w, z = p.Panel(c).indices(n)
        assert (
            q[
                4 * c + 2 * w + z,
                s,
                0,
                b * 96 + 3 * (offset // 2) + j,
                k // 2,
                offset % 2,
                0,
            ]
            == x[j, row, 0, offset, 0]
        )
