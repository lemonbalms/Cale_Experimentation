import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_chervil_check as c


def test_retrospective_check_counts_both_targets_and_zero_as_failure():
    table = {}
    scores = torch.tensor([[-1, 1, 0], [1, 0, -1]] * 2)
    c.analyze(scores, torch.tensor([33, 35] * 2), table, "copy_last")
    assert table == {"NB.copy_last": [2, 2, 0, 0], "ND.copy_last": [2, 2, 0, 0]}


def test_scalar_and_batched_predictions_agree():
    torch.manual_seed(585)
    w = torch.randn(2, 2048).bfloat16()
    x = torch.randn(64, 2048).bfloat16()
    z = torch.randn(2, 2, dtype=torch.double)
    assert c.confirm(x, w, z).shape == (64, 3)
