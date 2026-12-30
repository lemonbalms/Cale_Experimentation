"""The A to C score ordering and unique full-vocabulary victory can differ."""

import numpy as np

from experiments.cale import pivot_walnut_cases as cases


def test_separate_pair_ordering_from_full_vocabulary_and_tied_maxima():
    raw = [
        [4, 0, 3, 0, 0, 32, 34, 4, 3],
        [4, 0, 3, 0, 7, 39, 32, 7, 4],
        [4, 0, 2, 0, 4, 32, 39, 4, 4],
        [1, 0, 3, 0, 0, 34, 32, 3, 1],
    ]
    z = cases.compare(raw, [0, 1, 2, 3])
    d = cases.describe(np.tile(z, (24, 1)))
    assert d["A_above_C"] == 72 and d["A_wins"] == 24
    assert d["C_wins"] == d["ties"] == 24
    assert d["A_margin"] == -1.0 and d["C_minus_A"] == -0.5
