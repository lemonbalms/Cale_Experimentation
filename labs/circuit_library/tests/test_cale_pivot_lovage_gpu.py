import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_lovage_gpu as gpu
from experiments.cale import pivot_lovage_mixer as r


def test_frozen_competitor_and_tie_multiplicity():
    y = torch.tensor([[2.0, 4.0, 2.0], [3.0, 8.0, 2.0], [4.0, 4.0, 4.0]])
    t = torch.tensor([1, 0, 2])
    frozen, count = r.freeze(y, t)
    assert frozen.tolist()[1] == 1 and (t != frozen).all()
    assert count == [2, 1, 3]
    assert r.pack(y, torch.zeros((3, 4), dtype=torch.long))[0][-2:] == [4, 2]


def test_projection_restores_source_when_only_one_direction_moves():
    x = torch.tensor([[1.0, 2.0, 3.0]])
    y = x + torch.tensor([3.0, 0.0, 0.0])
    z, held, stats = r.projection(x, y, torch.tensor([-2.0, 0.0, 0.0]))
    assert torch.equal(z, y) and torch.equal(held, x)
    assert stats == [[9, 9, 0, 0]]
    with pytest.raises(ValueError, match="projection"):
        r.projection(x, y, torch.zeros(3))


def test_group_and_scale_separation_in_frozen_mixer():
    x = torch.ones(2, 16, dtype=torch.bfloat16)
    y = x.clone()
    y[:, 4:8] *= 2
    w = [torch.zeros(*shape, dtype=x.dtype) for shape in [(16,), (2, 16), (16, 2)]]
    z, _ = r.vectors(x, y, w, torch.ones(4))
    assert len(z) == 26 and z["0"].equal(z["7"])
    assert z["+raw2"].equal(z["1"]) and z["-raw2"].equal(z["0"])
    assert (z["1"] > z["0"]).all() and (z["2"] < z["0"]).all()
    assert z["+mix2"].equal(z["0"])
    assert r.swap(x.reshape(2, 1, 4, -1), y.reshape(2, 1, 4, -1), 1).flatten(1).equal(y)


def test_swapped_rows_leave_all_other_candidates_unchanged():
    x = torch.arange(80).reshape(2, 40)
    y = x + 100
    z = r.switch(x, y)
    assert (x != z).sum() == 2 and z[:, 33].equal(y[:, 33]) and r.switch(z, x).equal(x)
    assert gpu.p.TAILS == 126720
