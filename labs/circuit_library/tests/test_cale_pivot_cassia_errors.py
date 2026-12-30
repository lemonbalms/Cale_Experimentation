import numpy as np

from experiments.cale.pivot_cassia_errors import counts


def test_native_strata_separate_ties_and_both_mistakes_from_genuine_losses():
    truth = np.array([33, 34, 33, 34, 34])
    pred = np.array([1, 1, -1, -1, 1])
    x = np.zeros((5, 10))
    x[:, 5] = [33, 34, 34, 33, 36]
    x[:, 7] = [1, 0, 1, 1, 1]
    y = x.copy()
    y[:, 5] = truth
    y[:, 7] = 1
    y[0, 5] = 34
    rows = counts(x, pred, truth, {"up": np.stack([y, x])})
    assert all(
        a["n"] == 1 and a["changes"]["up"]["all"] == [1, 0] for a in rows.values()
    )
    assert rows["missB"]["changes"]["up"]["reader_right"] == [0, 0]
    assert rows["extraB"]["changes"]["up"]["reader_right"] == [1, 0]
