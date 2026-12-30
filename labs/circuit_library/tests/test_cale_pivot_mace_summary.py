import pytest

from experiments.cale.pivot_mace_summary import counts


def test_moving_both_ways_through_ties_cannot_be_labeled_corrected_errors():
    assert counts([[6, 1, 2], [3, 4, 5], [7, 8, 9]]) == {
        "before": 9,
        "after": 16,
        "gain_tie": 3,
        "gain_wrong": 7,
        "loss_tie": 1,
        "loss_wrong": 2,
    }
    with pytest.raises(ValueError, match="transition matrix"):
        counts([[6, -1, 2], [3, 4, 5], [7, 8, 9]])
