"""Verify ties, widening, endpoint orientation and one-way width selection."""

import numpy as np
import pytest

from experiments.cale import pivot_mango_bits as b


def test_rounding_matches_native_for_normals_and_ties():
    z = np.array([1 + 1 / 256, 1 + 3 / 256, -1 - 1 / 256, 1.99609375, 0])
    assert b.cast(z, 7).tolist() == [1.0, 1.015625, -1.0, 2.0, 0.0]
    x = np.random.default_rng(513).normal(size=10000) * 20
    assert np.array_equal(b.cast(x, 7), b.data.bf16(x))
    assert np.array_equal(b.cast(x, 23), x.astype(np.float32))
    with pytest.raises(ValueError, match="finite"):
        b.cast(np.array([np.nan]), 7)


def test_holdout_cannot_select_or_save_a_failed_width():
    a = {str(j): {"pass": j >= 7 and j != 9} for j in b.WIDTHS}
    held = {str(j): {"pass": j != 10} for j in b.WIDTHS}
    assert b.choose(a, held) == {"width": 10, "replicated": False, "higher_also": False}
    a["23"]["pass"] = False
    assert b.choose(a, held)["width"] is None


def test_change_uses_both_endpoints_and_signed_rows():
    x = np.tile([[13.0, 11.0], [9.0, 12.0]], (384, 16, 1, 1))
    assert np.all(b.change(x) == 5)
    profiles = b.dose(x)
    assert all(
        z["native_equal"] == 384 and z["pass"] and z["score_equal"] == 1536
        for z in profiles.values()
    )
