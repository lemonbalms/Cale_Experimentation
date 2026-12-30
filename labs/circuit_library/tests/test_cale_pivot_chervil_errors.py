import numpy as np

from experiments.cale.pivot_chervil_errors import counts


def test_ties_stay_separate_and_only_original_errors_are_followed():
    z = np.array([[1, 3, 0, 0, 0], [-1, 1, -1, 1, 0], [1, 0, 2, 0, 0]])
    d = counts(z)
    assert d["matched"] == 1 and d["discrepancies"] == 2
    assert d["within_discrepancies"]["HH"] == {"agree": 0, "tie": 1, "opposite": 1}
    assert d["within_discrepancies"]["ZH"]["agree"] == 2
    assert d["within_discrepancies"]["cutA_H"]["opposite"] == 1
    assert d["within_discrepancies"]["HZ"]["tie"] == 2
