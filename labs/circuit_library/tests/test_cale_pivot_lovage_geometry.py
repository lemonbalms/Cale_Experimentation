import numpy as np
import pytest

from experiments.cale import pivot_lovage_geometry as g


def test_projection_causes_a_predictable_other_letter_shift():
    w = np.zeros((26, 3))
    w[1] = [3, 4, 0]
    w[7] = [1.5, 2, 1]
    w[8] = [0, 0, 7]
    w[9] = [-3, -4, 0]
    beta = g.slopes(w)
    assert list(beta[[1, 7, 8, 9]]) == [1, 0.5, 0, -1]
    d = g.moments([(beta[7], 2, 1), (beta[9], 3, -3)])
    assert d["mean_abs_error"] == 0 and d["zero_error"] == 2
    assert d["predicted_other"] == d["actual_other"] == -1
    with pytest.raises(ValueError, match="rows"):
        g.slopes(w * 0)
