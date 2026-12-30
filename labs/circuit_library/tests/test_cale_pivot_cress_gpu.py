import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_cress_gpu as g


def test_isolate_and_hold_back_rank_one_in_original_precision():
    x = torch.zeros(64, 8, dtype=torch.bfloat16)
    y = x.clone()
    y[:, 1] = 2
    y[:, 2] = 4
    v = torch.eye(8, dtype=torch.double)[[1, 3, 7]]
    arms, undo, geo = g.controls(x, y, v)
    reverse, back, _ = g.controls(y, x, v)
    assert undo.equal(x) and back.equal(y)
    assert arms[0].equal(y - reverse[0])
    assert arms[1].equal(-arms[2])
    assert arms[3].equal(torch.roll(arms[0], 2, dims=1))
    for d in geo:
        assert d["energy"] == [640, 128, 0, 128, 0]
        assert [d["gram"][k][k] for k in range(5)] == [128] * 5
        assert d["gram"][0][1] == 0


def test_zero_projection_does_not_move_control():
    x = torch.zeros(64, 8, dtype=torch.bfloat16)
    y = x.clone()
    y[:, 2] = 1
    a, _, geo = g.controls(x, y, torch.eye(8, dtype=torch.double)[[1, 3, 7]])
    assert not a.any() and geo[0]["energy"] == [32, 0, 0, 0, 0]
