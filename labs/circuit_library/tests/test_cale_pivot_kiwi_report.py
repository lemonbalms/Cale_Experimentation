"""Check numerical diagnostics, and reject missing and mismatched evidence."""

import numpy as np
import pytest

from experiments.cale import pivot_kiwi_report as r


def test_no_dilution_of_single_bad_group():
    v = np.ones((96, 2))
    g = np.tile([[1.0, 0, 0], [0, 1.0, -1.0], [0, -1.0, 1.0]], (96, 2, 1, 1))
    left = v * 0.01
    assert r.data.geometry(g, v, left, v)["valid"]
    left[::3, 1] = 0.051
    assert not r.data.geometry(g, v, left, v)["valid"]
    assert not r.data.geometry(g, v * 0, left * 0, v)["valid"]


def test_corner_interactions_are_shared_and_close():
    z = np.zeros((3, 9))
    z[:, 7] = 6
    np.testing.assert_allclose(r.allocation(z), 2)
    z[:, [1, 3, 5, 7]] += 4
    np.testing.assert_allclose(r.allocation(z), np.tile([6, 2, 2], (3, 1)))


def test_relative_and_sign_require_both_and_nonzero_signal():
    z = np.ones(10)
    assert r.fit(z, 0.81 * z)["pass"]
    assert not r.fit(z, 0.79 * z)["pass"]
    z[:2] = 0.001
    pred = z.copy()
    pred[:2] *= -1
    assert not r.fit(z, pred)["pass"]
    assert not r.fit(z * 0, z * 0)["pass"]


def test_bad_forward_closure_and_unequal_endpoints_rejected():
    p = r.p
    row = {
        "controls": dict.fromkeys(p.DIRECT),
        "predictions": dict.fromkeys(p.BASES, np.zeros((64, 9))),
        "step": np.ones(64),
        "scores": dict.fromkeys(r.data.NAMES, np.zeros((64, 10))),
        "weights": dict.fromkeys(p.EDITS),
    }
    row["predictions"]["original"][0, -1] = 0.01
    with pytest.raises(ValueError, match="forward and reverse"):
        r.data.validate_route(row)
    row["scores"]["host"] = np.ones((64, 10))
    with pytest.raises(ValueError, match="host restoration"):
        r.data.validate_route(row)
