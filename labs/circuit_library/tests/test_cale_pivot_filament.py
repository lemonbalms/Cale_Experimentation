import pytest

from experiments.cale import pivot_filament as p


def test_separate_projections_and_unseen_stems():
    assert len(set(p.ARMS)) == len(p.ARMS) == 16
    before = {frozenset(a[:-1]) for a, b in p.prev.pairs()}
    assert before.isdisjoint(frozenset(a[:-1]) for a, b in p.pairs())


def test_held_axis_preserves_unselected_coordinates_and_orientation():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_filament_gpu as g

    x = torch.zeros(4, 8192)
    x[:, 0] = torch.tensor([3, 1, -1, 4])
    x[:, 1] = torch.tensor([17, 19, 11, 13])
    d = torch.zeros(8192, dtype=torch.float64)
    d[0] = 2
    z, _ = g.project(x, torch.tensor([33, 35, 35, 33]), "BD", d)
    assert tuple(z) == p.ARMS
    assert z["axis"][:, 0].tolist() == [1, 3, 4, -1]
    assert z["constant"][:, 0].tolist() == [1, 3, 1, 2]
    assert z["axis"][:, 1:].equal(x[:, 1:])
    assert z["rest"][:, 0].equal(x[:, 0])
    assert z["rest"][:, 1].tolist() == [19, 17, 13, 11]
