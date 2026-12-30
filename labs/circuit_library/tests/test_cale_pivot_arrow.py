import json

import pytest

from experiments.cale import pivot_arrow as p


def test_sealed_disjoint_samples():
    assert p.spec() == json.loads((p.ROOT / "pivot-arrow-inputs.json").read_text())
    assert (
        len(p.pairs()) == 288 and len({frozenset(x[:-1]) for x, y in p.pairs()}) == 288
    )
    for i, (x, y) in enumerate(p.pairs()):
        assert x[:-1] == y[:-1] and {x[-1], y[-1]} == set(p.PANELS[i // 96])


def test_exchange_both_backgrounds_and_return():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_arrow_gpu as g

    x = t.tensor(
        [[1, 2, 3, 4], [5, 4, 3, 2], [3, 4, 1, 2], [3, 4, 1, 2]], dtype=t.bfloat16
    )
    edits, rec = g.changes(x, t.eye(4, dtype=t.double)[:3])
    assert tuple(edits) == p.ARMS and edits["axis"][0].tolist() == [5, 2, 3, 4]
    assert edits["rest"][0].tolist() == [1, 4, 3, 2]
    assert g.peer(edits["native.swap"]).equal(x)
    assert edits["B"][0, 0] == 2 and edits["D"][0, 0] == 0
    assert edits["common_plus"][0, 1] == 3 and edits["random_minus"][0, 2] == 2
    assert edits["axis"][2].equal(x[2])
    assert rec["decomposition"][0] == [24, 4, 0, 0]
    assert t.tensor(rec["turns"])[0, :, 0, 1:].abs().max() == 0


def test_probe_directions_are_fixed_unit_vectors():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_arrow_gpu as g

    v = g.directions(p.ROOT)
    assert t.equal(v, g.directions(p.ROOT))
    assert t.allclose(v.norm(dim=1), t.ones(3, dtype=v.dtype))
    assert (v[1:] @ v[0]).abs().max() < 1e-12
