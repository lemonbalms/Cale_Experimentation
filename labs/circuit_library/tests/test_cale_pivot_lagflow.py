import json

import pytest

from experiments.cale import pivot_lagflow as p


def test_disjoint_inputs():
    assert p.spec() == json.loads((p.ROOT / "pivot-lagflow-inputs.json").read_bytes())
    assert (
        len(set(json.loads((p.ROOT / "pivot-lagflow-tokens.json").read_bytes()))) == 3
    )
    new = {
        frozenset(q)
        for s in p.stems()
        for i in (0, 2)
        for q in p.w.diction.prev.variants(s)[i]
    }
    assert len(p.stems()) == 192 and new.isdisjoint(p.used()[2])


def test_call_budget_and_balanced_endpoints():
    assert len(set(p.ARMS)) == len(p.ARMS) == 108
    assert p.CALLS[-4:] == (3648, 3520, 3648, 3520)
    assert set(p.BASE) == {arm for pair in p.PAIRS.values() for arm in pair}


def test_lag_cross_and_live_row():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_lagflow_gpu as g

    a = t.zeros(2, 6144, 4, dtype=t.bfloat16)
    b = a.clone()
    b[:, :, 2:] = 2
    x = a.clone()
    x[:, :, 3] = 3
    for m in range(16):
        for j, i in enumerate((36, 38)):
            v = g.choose(x, a, b, f"m{m}", i, {})
            assert not v[:, :, :2].any()
            for pos in range(2):
                assert (
                    v[:, :, pos + 2] == (2 if m & (1 << (2 * j + pos)) else 0)
                ).all()
    assert g.choose(x, a, b, "layer36", 38, {}).equal(x)
    assert g.choose(x, a, b, "undo", 38, {}).equal(x)
    y = g.choose(x, a, b, "lag", 38, {})
    assert (y[:, :, 2] == 2).all() and (y[:, :, 3] == 3).all()
    assert (
        g.choose(x, a, b, "key", 36, {}) + g.choose(x, a, b, "value", 36, {})
    ).equal(y + x)
    log = {"norms": []}
    rot = g.choose(x, a, b, "turn", 38, log)
    assert (
        rot[:, :, 3].equal(x[:, :, 3])
        and (rot[:, :, 2].float() * b[:, :, 2]).sum() == 0
    )
    assert log["norms"][0][0] == log["norms"][0][1]
    assert not a.any()


def test_reconstruction_uses_archived_tap():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_lagflow_gpu as g

    x = t.tensor([[[1, 2, 3, 4], [1, 2, 3, 4]]], dtype=t.bfloat16)
    w = t.tensor([[1, 2, -100, 1], [0, 0, 2, -1]], dtype=t.bfloat16)
    restored = g.arithmetic(x, w, t.tensor([2, 1]))
    assert restored.equal(t.nn.functional.silu(t.tensor([[15.0, -1.0]])).bfloat16())
    assert w[0, 2] == -100
