import json

import pytest

from experiments.cale import pivot_inlet as p


def test_separate_from_arrow_and_prior_pairs():
    assert json.loads((p.ROOT / "pivot-inlet-inputs.json").read_text()) == p.spec()
    both = p.prev.pairs() + p.pairs()
    assert len({frozenset(x[:-1]) for x, y in both}) == 576
    assert len({frozenset(x) for pair in both for x in pair}) == 1152
    assert len(set(p.ARMS)) == len(p.ARMS) == 32


def test_modifies_exactly_one_head_and_position():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_inlet_gpu as g

    z = t.zeros((64, 64, 32, 128), dtype=t.bfloat16).transpose(0, 1)
    y = g.write(z, t.ones((64, 128)))
    assert t.count_nonzero(z) == 0 and t.count_nonzero(y) == 64 * 128
    assert y[:, -1, 5].eq(1).all()
    assert g.write(z.contiguous().view(-1, 128), g.last(y)).view_as(z).equal(y)


def test_natural_single_source_is_not_its_peer():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_inlet_gpu as g

    x = t.tensor([[1.0, 8.0, 3.0, 5.0], [0.0, 4.0, 2.0, 3.0]])
    y = t.tensor([[7.0, 2.0, 3.0, 6.0], [1.0, 3.0, 2.0, 3.0]])
    moves, gram = g.before(x)
    assert moves["move"].equal(x.flip(0)) and gram[:, 0, 1:].eq(0).all()
    parts, d, turns = g.after(x, y, t.tensor([1.0, 0.0, 0.0, 0.0], dtype=t.double))
    assert parts["axis"][0].tolist() == [7.0, 8.0, 3.0, 5.0]
    assert parts["rest"][0].tolist() == [1.0, 2.0, 3.0, 6.0]
    assert (parts["rest"] + parts["axis"] - x).equal(y)
    assert d[:, 1].tolist() == [6.0, 1.0] and turns[:, :, 0, 1:].eq(0).all()
