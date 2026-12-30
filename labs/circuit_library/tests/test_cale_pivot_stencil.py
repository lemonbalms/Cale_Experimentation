import json

import pytest

from experiments.cale import pivot_stencil as p


def test_stencil_plan_and_inventory():
    assert json.loads((p.ROOT / "pivot-stencil-inputs.json").read_text()) == p.spec()
    pairs = [pair for m in (p.source, p.prev.prev, p.prev, p) for pair in m.pairs()]
    assert len(set(p.ARMS)) == len(p.ARMS) == 55
    assert len({frozenset(x[:-1]) for x, y in pairs}) == 4 * 288
    assert len({frozenset(x) for pair in pairs for x in pair}) == 8 * 288


def test_indexing_the_causal_taps_and_undo():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_stencil_gpu as g

    assert g.support((61, 63)) == {61, 62, 63}
    assert g.support((58,)) == {58, 59, 60, 61}
    x = torch.arange(6 * 64 * 4).reshape(6, 64, 4)
    for idx in p.BLOCKS.values():
        y = g.swap(x, idx)
        assert (y != x).sum() == len(idx) * 6 * 4
        assert g.swap(y, idx).equal(x)
        assert g.arrow.peer(y).equal(g.swap(g.arrow.peer(x), idx))
        assert y[2, list(idx)].equal(x[3, list(idx)])


def test_controls_keep_the_other_positions_and_match_the_changed_input():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_stencil_gpu as g

    x = torch.randn(6, 64, 128, generator=torch.Generator().manual_seed(14))
    turns, gram = g.controls(x, (61, 63))
    a = torch.tensor(gram)
    assert a.shape == (6, 3, 3)
    assert (a[:, 0, 1:].abs() / a[:, 0, :1]).max() < 1e-5
    assert torch.allclose(a.diagonal(dim1=-2, dim2=-1), a[:, 0, :1])
    assert all(v[:, 62].equal(x[:, 62]) for v in turns.values())
