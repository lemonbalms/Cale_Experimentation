"""Do not count ties as strict wins or wordings as independent lists."""

import numpy as np
import pytest

from experiments.cale import pivot_yew_misses as m


def test_rank_loss_and_pair_tie_are_counted_separately():
    wins = np.tile([6, 2, 3, 0, 0, 32, 34, 6, 3], (2, 2, 1))
    alt = np.array(
        [
            [[6, 2, 6, 0, 0, 32, 34, 6, 6], [6, 2, 4, 0, 0, 32, 64, 6, 6]],
            [[6, 2, 9, 0, 0, 34, 32, 9, 6], [6, 2, 7, 0, 0, 70, 34, 9, 7]],
        ]
    )
    result = m.misses(wins, alt, 32)
    assert result["count"] == 4 and result["lists"] == 2
    assert all(
        result[k] == 1 for k in ["tie_peer", "tie_other", "lost_peer", "lost_other"]
    )
    assert result["largest_deficit"] == 3 and result["largest_gain"] == 6


def test_ratio_resamples_the_four_wordings_together():
    x = np.ones((4, 96), dtype=bool)
    y = x.copy()
    y[:2] = False
    assert m.frequency(x, y) == [0.5, 0.5, 0.5]
    with pytest.raises(ValueError):
        m.frequency(y, x)
