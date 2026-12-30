"""A preference and a change following the target must not be conflated."""

import numpy as np
import pytest

from experiments.cale import pivot_pear_balance as b


def test_per_stem_shared_and_differential_changes():
    raw = np.tile([[-3.0, 5.0]], (96, 1))
    assert np.all(b.split(raw)["common"] == 1)
    assert np.all(b.split(raw)["tracking"] == 4)
    assert b.summary([raw] * 4)["both_correct"] == 96
    raw[:] = [1, 1]
    assert b.summary([raw] * 4)["both_positive"] == 96
    assert b.summary([raw, -raw, raw, -raw])["ties"] == 96
    with pytest.raises(ValueError, match="oriented pair"):
        b.split(raw.T)


def test_weight_baseline_is_specific_to_each_matrix():
    v = dict.fromkeys(b.data.NAMES, 0)
    v.update(
        switch=4,
        host=7,
        edit_switch_live=60,
        edit_host_live=59,
        sw_drop=9,
        nt_drop=12,
        edit_sw_drop_live=63,
        edit_nt_drop_live=60,
    )
    z = b.response(v.__getitem__)
    assert z["loss_sw_drop"] == 2 and z["loss_nt_drop"] == 4
