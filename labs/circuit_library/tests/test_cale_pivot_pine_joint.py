"""Paired joint-only transitions, conditioned on actual loss."""

import numpy as np
import pytest

from experiments.cale.pivot_pine_joint import describe


def test_either_path_alone_or_an_initial_error_excludes_a_joint_rescue():
    def rows(row):
        return np.tile(row, (4, 1))

    native = rows([1, 1, 1, 1, 0, 1, 1])
    start = rows([-1, -1, -1, 0, -1, 1, -1])
    final = rows([0, 1, 0, 0, 0, 0, 1])
    mlp = rows([0, 0, 1, 0, 0, 0, 0])
    both = rows([1, 1, 1, 0, 1, 1, 0])
    both[0, 0] = 0
    assert describe(native, start, final, mlp, both) == {
        "lost": 20,
        "recovered": 11,
        "joint_only": 3,
        "distinct_lists": 1,
        "all_wordings": 0,
        "final_without_joint": 4,
        "mlp_without_joint": 0,
        "still_wrong": 9,
        "missed_all_wordings": 2,
    }
    with pytest.raises(ValueError):
        describe(*([start[:3]] * 5))
