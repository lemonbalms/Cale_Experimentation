"""Verify within-stem direction differences for each recalibrated source."""

import numpy as np

from experiments.cale import pivot_kiwi_balance as b


def test_offsets_and_foreign_exchange():
    states = {}
    for j, arm in enumerate(b.p.BASES):
        src = 20.0 * j
        states[arm + "_source"] = src
        shift = np.array([-3.0, 1.0]) * (j + 1)
        states[arm + "_frozen"] = src + shift
        states[arm + "_live"] = src + 3 * shift
    z = b.response(states.__getitem__)
    np.testing.assert_array_equal(z["foreign_vs_local_update"], [-6.0, 2.0])
    np.testing.assert_array_equal(z["original_vs_raw_live"], [9.0, -3.0])
    np.testing.assert_array_equal(z["raw_vs_static_frozen"], [3.0, -1.0])
    parts = b.split(np.tile(z["original_live"], (96, 1)))
    assert (parts["tracking"] == 6).all()
    assert (parts["common"] == -3).all()
