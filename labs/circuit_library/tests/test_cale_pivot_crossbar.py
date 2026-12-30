import pytest

from experiments.cale import pivot_crossbar as p


def test_diagonal_and_crossed_arms_only_touch_the_receiver():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_crossbar_gpu as g

    h = t.ones(1, 1, 4, 2, dtype=t.bfloat16)
    delta = t.arange(1, 5, dtype=t.float32).view(1, 1, 4, 1).expand_as(h)
    rms = t.arange(1, 5, dtype=t.float32).view(1, 1, 4, 1)
    gate = t.full((1, 1, 8), 0.5, dtype=t.bfloat16)
    scale = t.zeros(8)
    origin = g.apply_reader(h, rms, gate, scale)
    for i in range(4):
        for j in range(4):
            x = g.transport(h, delta, i, j)
            assert (x[:, :, j] == i + 2).all() and (x != 1).sum() == 2
            assert (
                g.apply_reader(x, rms, gate, scale) - origin == (i + 1) * (j + 1) / 8
            ).all()
    assert (h == 1).all()


def test_new_pairs_are_disjoint_with_frozen_stream():
    rows = p.pairs() + p.prev.pairs() + p.prev.prev.pairs()
    assert p.TARGET == 3
    assert len({frozenset(x[:-1]) for x, _ in rows}) == len(rows) == 576
    assert len({frozenset(x) for row in rows for x in row}) == 1152
    assert [len(p.layout(j)) for j in range(3)] == [8, 8, 8]
