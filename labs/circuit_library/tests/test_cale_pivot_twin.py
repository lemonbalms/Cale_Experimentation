import json

import pytest

from experiments.cale import pivot_twin as p


def test_independent_sample_and_selected_factor():
    assert p.spec() == json.loads((p.ROOT / "pivot-twin-inputs.json").read_text())
    assert p.BIT == 1 << p.prev.SITES.index(p.SITE)
    rows = p.pairs() + p.prev.pairs()
    assert len({frozenset(x[:-1]) for x, _ in rows}) == 384
    assert len({frozenset(x) for row in rows for x in row}) == 768


def test_exchange_center_difference_direction_and_length_independently():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_twin_gpu as g

    a = t.tensor([[4.0, 1], [0, 1], [1, 1], [1, 1]])
    b = t.tensor([[0.0, 2], [0, -4], [1, 0], [1, 2]])
    y, ctrl, geo = g.split(a, b)
    assert tuple(y) == p.EDITS
    assert y["center"][:2].tolist() == [[2, -1], [-2, -1]]
    assert y["difference"][:2].tolist() == [[2, 4], [2, -2]]
    assert y["length"][:2].tolist() == [[5, 1], [-1, 1]]
    assert y["direction"][:2].tolist() == [[2, 3], [2, -1]]
    assert y["length"][2:].equal(a[2:])
    assert geo[0, :3].tolist() == [2, 3, 0] and not ctrl[:, 2::2].any()
