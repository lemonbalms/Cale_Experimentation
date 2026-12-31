"""Counterexamples for the post hoc interaction diagnostic."""

import numpy as np
import pytest

from experiments.cale import pivot_fjord_interaction as analysis


def test_key_reverses_the_joint_change_under_both_gates():
    y = np.arange(96)[None, :] + np.arange(16)[:, None]
    assert not analysis.joint(y).any()
    for m, delta in [(9, -1), (11, -2), (13, 3), (15, 4)]:
        y[m] -= delta
    effects = analysis.joint(y)
    assert effects.shape == (2, 2, 96)
    assert effects[:, :, 0].tolist() == [[-1, -2], [3, 4]]
    with pytest.raises(ValueError, match="factor grid"):
        analysis.joint(y[1:])


def test_condition_means_can_flip_without_any_individual_flip():
    x = np.zeros((16, 2, 96))
    x[:, 0, :48] = -1
    x[:, 1, 48:] = 1
    totals = analysis.flips(x)
    assert totals == {
        "original_key": -0.5,
        "swapped_key": 0.5,
        "conditions": 16,
        "inputs": 0,
    }
    x[0, 1, 0] = 1
    assert analysis.flips(x)["inputs"] == 1
    with pytest.raises(ValueError, match="conditions"):
        analysis.flips(x[:-1])
