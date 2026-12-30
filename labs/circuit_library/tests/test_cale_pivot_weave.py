import json

import pytest

from experiments.cale import pivot_weave as p


def test_crossed_conditions_and_disjoint_stems():
    assert json.loads((p.ROOT / "pivot-weave-inputs.json").read_text()) == p.spec()
    a = p.prev.prev
    words = [
        pair
        for m in (p, p.prev, a, a.prev, a.prev.prev, a.source)
        for pair in m.pairs()
    ]
    assert len({frozenset(x[:-1]) for x, y in words}) == 1728
    assert len({frozenset(x) for pair in words for x in pair}) == 3456
    assert len(set(p.ARMS)) == len(p.ARMS) == 56
    assert len(p.STRICT) == 4 and set(p.STRICT) < set(p.ARMS)


def test_reciprocal_corners_and_output_directions():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_weave_gpu as g

    x = t.arange(8, dtype=t.float32).reshape(4, 2)
    z = x.square() + 1
    h = g.signals(x, z, t.mul)
    assert h["w"].equal(x * g.peer(z)) and h["z"].equal(g.peer(x) * z)
    ids = t.tensor([2, 1, 0, 2])
    assert g.exact_gap(x, x, ids).equal(t.tensor([2, -10, -36, 52], dtype=t.float64))


def test_only_selected_backgrounds_change():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_weave_gpu as g

    h = t.arange(4 * 32 * 4).reshape(4, 32, 4).float()
    inputs = (t.cat((h[:, :5], h[:, 6:]), dim=1), h[:, 0], h[:, 1])
    mixes, gram = g.contexts(inputs)
    assert set(gram) == set(p.CONTROLS) and set(mixes) == set(p.MIX)
    for key in range(8):
        v = mixes[str(key)]
        y = g.join(v[0], h[:, 5])
        assert y[:, 5].equal(h[:, 5])
        for i, c in enumerate(v):
            assert c.equal(g.peer(inputs[i]) if key & (1 << i) else inputs[i])
    assert g.join(mixes["7"][0], g.peer(h[:, 5])).equal(g.peer(h))
