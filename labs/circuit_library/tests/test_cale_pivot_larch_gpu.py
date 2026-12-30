"""Synthetic checks of content, route and gain swaps independent of the model."""

import pytest


def test_every_crossover_keeps_the_selected_residual():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_larch_gpu as g

    states = [
        {
            "z": t.full((2, 8), 100 * q),
            "mlp": t.full((2, 2), 10 + q),
            "mlp_gain": t.full((2, 4), 1 + q),
        }
        for q in range(4)
    ]
    for z in range(4):
        for value in range(4):
            for gain in range(4):
                out = g.crossed(states, z, value + 4 * gain)
                assert (out == 100 * z + (10 + value) * (1 + gain)).all()


def test_experts_use_the_right_route_weights_and_gate(monkeypatch):
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_larch_gpu as g

    def expert(ex, x, idx, weights):
        return x + idx * weights

    monkeypatch.setattr(g.w.prior.tally, "fixed", expert)
    states = []
    for k in (0, 1):
        x = t.full((3, 2), k + 1.0)
        idx = t.full_like(x, 2 + k)
        w = t.full_like(x, 3 + 2 * k)
        routed = expert(None, x, idx, w)
        gate = t.full_like(x, -1.0 + k)
        shared = 10 * x
        states.append(
            {
                "x": x,
                "ids": idx,
                "weight": w,
                "gate": gate,
                "shared": shared,
                "routed": routed,
                "mlp": routed + shared * gate.sigmoid(),
            }
        )
    items = g.decompose(None, *states)
    for i, y in enumerate(items):
        v, r, s = (int(bool(i & bit)) for bit in (1, 2, 4))
        expected = (
            1 + v + (2 + r) * (3 + 2 * r) + 10 * (1 + s) * t.tensor(-1.0 + s).sigmoid()
        )
        assert t.allclose(y, expected)
    states[1]["mlp"] += 1
    with pytest.raises(ValueError, match="expert endpoints"):
        g.decompose(None, *states)
