import json

import pytest

from experiments.cale import pivot_lattice as p


def test_separate_pairs_and_identical_gate():
    assert p.spec() == json.loads((p.ROOT / "pivot-lattice-inputs.json").read_text())
    pairs = p.pairs() + p.prev.pairs() + p.prev.prev.pairs() + p.prev.prev.prev.pairs()
    assert len({frozenset(a[:-1]) for a, b in pairs}) == 1152
    assert len({frozenset(x) for pair in pairs for x in pair}) == 2304
    assert p.PLAN["plan"] == p.prev.PLAN


def test_coordinate_permutation_and_both_signs():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_lattice_gpu as g

    native = t.tensor([[4.0, 1.0, 2.0, 3.0]])
    d = t.tensor([[2.0, 1.0, 3.0, 2.0]])
    out = g.rotate(native, native + d)
    assert (out["plus"] - native).tolist() == [[-2.0, 3.0, -1.0, 2.0]]
    assert t.equal(out["minus"] - native, native - out["plus"])
    assert ((out["plus"] - native) * d).sum() == 0 and t.equal(
        d.norm(), (out["plus"] - native).norm()
    )
    assert t.equal(g.rotate(native, native)["minus"], native)


def test_similar_spacing_preserves_small_steps():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_lattice_gpu as g

    native = t.tensor([[1.0, 256.0, 1.0, 256.0]], dtype=t.bfloat16)
    edit = native.clone()
    edit[:, ::2] += 0.015625
    assert g.rotate(native, edit, False)["plus"].equal(native)
    d = (edit - native).float()
    for out in g.rotate(native, edit).values():
        delta = (out - native).float()
        assert delta.norm() == d.norm() and not delta.flatten().dot(d.flatten())
