import numpy as np

from experiments.cale import pivot_anise_strata as s


def test_signed_ranking_keeps_errors_and_uses_stem_order_for_ties():
    z = np.zeros((96, 9))
    z[:, 4] = 1
    z[:, 5] = 35
    z[:, 7] = 1
    z[[92, 94], 4] = -2
    z[95, 4] = 0
    truth = np.full(96, 35)
    truth[[92, 94, 95]] = 33
    assert s.lowest(z, truth) == [92, 94, 95, *range(9)]
