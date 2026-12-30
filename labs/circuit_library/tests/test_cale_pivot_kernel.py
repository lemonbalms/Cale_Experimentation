import json

import pytest

from experiments.cale import pivot_kernel as p


def test_411_frozen_and_disjoint():
    assert json.loads((p.ROOT / "pivot-kernel-inputs.json").read_text()) == p.spec()
    assert len(set(p.ARMS)) == len(p.ARMS) == 65
    prev = p.prev
    pairs = [
        pair
        for module in (p, prev, prev.prev, prev.prev.prev, prev.source)
        for pair in module.pairs()
    ]
    assert len({frozenset(a[:-1]) for a, b in pairs}) == 5 * 288
    assert len({frozenset(a) for pair in pairs for a in pair}) == 10 * 288


def test_taps_use_oldest_bit_first_and_exclude_future():
    for slot in p.SLOTS:
        assert p.taps(slot, 1) == (slot - 3,) and p.taps(slot, 8) == (slot,)
        window = set(range(slot - 3, slot + 1))
        assert len({p.taps(slot, k) for k in range(16)}) == 16
        for k in range(16):
            assert set(p.taps(slot, k)) == window - set(p.taps(slot, k ^ 15))


def test_filter_does_not_leak_onto_sibling_edges():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_kernel_gpu as g

    x = torch.arange(2 * 64 * 3).reshape(2, 64, 3)
    for j in p.SLOTS:
        y = g.isolate(x, x + 3, j)
        assert y[:, j].equal(x[:, j] + 3) and (y != x).sum() == 6
        assert g.isolate(y, x, j).equal(x)
        assert g.isolate(x, x.flip(0), j).equal(g.s.swap(x, (j,)))
