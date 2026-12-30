"""Isolate rounding, aggregation, source offsets, transport and interval checks."""

import numpy as np
import pytest

from experiments.cale import pivot_mango_report as r

p = r.p


def fixture():
    # The end contrast rises by one under all-high and two under native.
    z = {k: np.zeros((64, *shape)) for k, shape in r.data.SHAPES.items()}
    z["cube"][:, :, :, 0] = 5
    z["cube"][:, :, 0, 1] = 16
    z["cube"][:, :8, 1, 1] = 18
    z["cube"][:, 8:, 1, 1] = 17
    z["delta"][:, 1] = 1
    z["exact"][:] = z["cube"][:, 8]
    z["round"][:] = z["exact"][:, 1]
    z["live_head"][:] = [5, 16]
    return z


def test_contrast_error_allocated_only_to_the_head():
    z = fixture()
    r.data.verify_run(
        z, z["cube"][:, 0, 0], z["cube"][:, 0, 1], np.zeros(64, dtype=bool)
    )
    z["live"] = z["round"]
    y, h, e = r.quantities(z)
    assert (e[0] == 1).all() and (e[8] == 0).all() and (e["live_head"] == -1).all()
    assert (e["round"] == 1).all()
    splits = r.increments(y, h)
    assert (splits["head"] == 1).all() and (splits["matmul"] == 1).all()
    assert not splits["rounding"].any()
    assert np.allclose(r.allocation(e)["head"], 1)
    assert not r.allocation(e)["mix"].any()


@pytest.mark.parametrize(
    ("k", "message"),
    [
        ("cube", "vocabulary read"),
        ("delta", "transport"),
        ("round", "blind cast"),
        ("exact", "cast endpoints"),
    ],
)
def test_rejects_unverified_evidence(k, message):
    z = fixture()
    a, b = z["cube"][:, 0, 0].copy(), z["cube"][:, 0, 1].copy()
    z[k].flat[0] += 1
    with pytest.raises(ValueError, match=message):
        r.data.verify_run(z, a, b, np.zeros(64, dtype=bool))


def test_allocation_splits_a_two_stage_interaction():
    errors = {m: np.ones(96) * (m & 9 != 9) for m in range(16)}
    a = r.allocation(errors)
    np.testing.assert_allclose(a["projection"], 0.5)
    np.testing.assert_allclose(a["head"], 0.5)
    assert not a["write"].any() and not a["mix"].any()


def test_sign_balance_ties_and_eligibility():
    errors = dict.fromkeys(r.SCENARIOS, np.ones(96))
    errors[8] = np.zeros(96)
    assert r.contrasts(errors, True)["head_vs_native"]["pos"]["pass"]
    assert not r.contrasts(errors, False)["head_vs_native"]["pos"]["pass"]
    errors[8][:24] = 1
    z = r.contrasts(errors, True)["head_vs_native"]["pos"]
    assert z["for"] == 72 and z["p"] < 0.025 / p.FAMILY and not z["pass"]
