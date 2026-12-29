"""Check readout fits, physical matrix copies, restoration and direct scoring."""

from types import SimpleNamespace

import numpy as np
import pytest

from experiments.cale import readmap as m


def test_incompatible_originals_are_rejected():
    z = {k: [1.0, 0, 0, 0] for k in m.CONDITIONS}
    rows = {k: z for k in m.TAGS}
    m.verify(rows, z, False)
    with pytest.raises(ValueError, match="restored"):
        m.verify(rows | {"restore": z | {"3": [1.0, 0, 0.5, 0]}}, z, False)
    with pytest.raises(ValueError, match="clean"):
        m.verify(rows, z | {"u1": [2.0, 0, 0, 0]}, False)
    with pytest.raises(ValueError, match="arms"):
        m.verify(rows, z, True)


def test_label_swing_and_controlled_native_losses_move_separately():
    z = {k: [1.0, 0, 0, 0] for k in m.CONDITIONS}
    z.update({"u1": [0, 2.0, 0, 0], "1": [0, 2.0, 0, 0], "2": [0, 2.0, 0, 0]})
    batch = [{"clean": z, "erase.all": z | {"u1": [3.0, 0, 0, 0]}}] * 96
    y = np.tile([0, 1, 1, 0], (96, 1))
    clean = m.measure(batch, y, "clean")
    v = m.summarize(batch, y, "erase.all", clean)
    assert v["wins"] == [96] * 4 and v["lost_native"] == [0] * 4
    assert v["swing"] == -2 and v["lost"] == 96 and v["joint"] == 0
    assert set(v["pair_losses"].values()) == {5.0}


def test_target_and_orthogonal_controls_are_reversible_real_weights():
    torch = pytest.importorskip("torch")
    from experiments.cale import readmap_gpu as g

    rng = torch.Generator().manual_seed(17)
    letters = torch.randn(4, 120, generator=rng, dtype=torch.float64)
    edges = torch.stack(
        [letters[j] - letters[i] for i in range(4) for j in range(i + 1, 4)]
    )
    spaces = g.basis(edges.repeat(16, 1), 31)
    x = spaces[0]
    assert torch.allclose(edges @ x @ x.T, edges)
    for b in spaces[1:]:
        assert (edges @ b).abs().max() < 1e-9
    with pytest.raises(ValueError, match="rank"):
        g.basis(torch.zeros(96, 120), 31)
    with torch.no_grad():
        linear = torch.nn.Linear(120, 64, dtype=torch.bfloat16, bias=False)
        linear.weight.copy_(torch.randn(64, 120, generator=rng))
        original = linear.weight.clone()
        copies, info = g.prepare(linear, spaces)
        assert info["residual"] < 0.05 and len(copies) == 4
        assert torch.equal(original, copies["restore"].weight)
        assert len({t.weight.data_ptr() for t in [linear, *copies.values()]}) == 5
        assert all(not torch.equal(original, copies[k].weight) for k in m.EDITS)
        layer = SimpleNamespace(self_attn=SimpleNamespace(v_proj=linear))
        with pytest.raises(RuntimeError), g.override(layer, copies["erase"]):
            assert layer.self_attn.v_proj is copies["erase"]
            raise RuntimeError()
        assert layer.self_attn.v_proj is linear and torch.equal(linear.weight, original)
