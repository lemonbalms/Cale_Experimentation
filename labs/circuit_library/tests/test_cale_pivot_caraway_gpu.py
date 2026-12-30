import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_caraway_calibrate as c
from experiments.cale import pivot_caraway_gpu as g


def test_fit_uses_balanced_counts_and_retains_both_polarities():
    y = torch.tensor([1, 0, 0, 1, 0], dtype=torch.bool)
    x = torch.tensor([1.0, 3.0, 4.0, 2.0, 5.0], dtype=torch.double)
    assert c.fit(x, y) == {"threshold": 2.5, "sign": -1, "balanced": 1.0}
    assert c.fit(-x, y) == {"threshold": -2.5, "sign": 1, "balanced": 1.0}
    assert issubclass(g.PrefixFold, g.g.base.fold.Fold)


def test_duplicates_do_not_allow_a_split_through_ties():
    y = torch.tensor([1, 0, 0, 1, 0], dtype=torch.bool)
    x = torch.tensor([1.0, 1.0, 5.0, 2.0, 3.0], dtype=torch.double)
    assert c.fit(x, y)["balanced"] == pytest.approx(5 / 6)
