"""Synthetic product and contribution checks before using the model."""

import pytest


def test_single_factor_changes_preserve_unselected_products():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_juniper_gpu as g

    def operands(a, b):
        z = t.ones((2, 4))
        return {"act": a * z, "up": b * z, "mid": a * b * z}

    x, y = operands(2, 3), operands(5, 7)
    opened, removed, act, up = g.substitutions(x, y, [1, 3])
    for col, expected in enumerate(([6, 35, 6, 6], [35, 6, 15, 14]) * 2):
        for val, v in zip((opened, removed, act, up), expected, strict=True):
            assert (val[:, col] == v).all()
    assert x["mid"].eq(6).all() and y["mid"].eq(35).all()
    assert g.substitutions(x, y, [])[0].equal(x["mid"])


def test_screen_uses_only_c_endpoints_and_restores_the_sign():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_juniper_gpu as g

    x = {
        "mid": t.zeros(64, 512),
        "gate": t.zeros(64, 1),
        "routed": t.zeros(64, 2048),
        "z": t.zeros(64, 8192),
        "mlp_gain": t.ones(64, 4),
    }
    b = t.zeros_like(x["mid"])
    b[::2] = 1
    b[1::2, 65] = -2
    b[1::2, 511] = 4

    def projection(v):
        return v.sum(1, keepdim=True).expand(-1, 2048)

    a = g.screen(
        projection,
        lambda v: v[:, :, :1],
        x,
        {"mid": b},
        t.ones(1, dtype=t.float64),
        t.tensor([32, 34] * 32),
    )
    expected = [0.0] * 512
    expected[65], expected[511] = -32, 64
    assert a == {"open": expected, "remove": expected}
    assert not x["mid"].any()
