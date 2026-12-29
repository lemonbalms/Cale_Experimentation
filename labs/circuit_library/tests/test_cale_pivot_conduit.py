import numpy as np
import pytest

from experiments.cale import pivot_conduit as p


def test_frozen_controls_and_no_validation_or_prefix_reuse():
    assert (
        p.frozen()["plan"]
        == "eae23e5668b3b115c18986a3e668b50ed47f2363dd6dd42003f4426578167d29"
    )
    old, seen = p.history()
    for i, panel in enumerate(p.samples()):
        n = 16 if i == 0 else 24
        assert len(panel) == 4 * n
        for j, (a, b) in enumerate(panel):
            assert a[:3] == b[:3] and a[-1] + b[-1] == p.PAIRS[j // n]
            if i == 0 and j < 32:
                assert [a, b] == p.prior.PLAN["panels"][0][j]
                continue
            assert frozenset(a[:3]) not in seen
            seen.add(frozenset(a[:3]))
            for word in (a, b):
                assert len(set(word)) == 4 and frozenset(word) not in old
                old.add(frozenset(word))
    for k in p.GROUPS:
        s = p.Study(k)
        assert len(s.I) == 16 and s.I["undo"] == 15
        assert [s.metadata(i)["pairs"] for i in range(3)] == [
            [g[i::3] for g in s.samples()[1:]] for i in range(3)
        ]


def test_head_ranking_is_equal_weighted_and_stable():
    e = np.ones((4, 3, 32)) / 32
    e[1, 2, 30] += 0.01
    e[1, 2, 31] -= 0.01
    assert p.selected(e) == {
        "v": [0, 1, 2, 3],
        "state": [0, 1, 2, 3],
        "out": [30, 0, 1, 2],
        "other": [3, 4, 5, 6],
    }
    with pytest.raises(ValueError):
        p.selected(e * 100)


def test_recurrence_formula_agrees_with_direct_state_update_on_grouped_heads():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_conduit_gpu as g

    t.manual_seed(332)
    q, k = t.randn(2, 4, 3, 2, 8)
    beta = t.rand(4, 3, 4)
    rate = -t.rand_like(beta)
    dv = t.randn(4, 4, 5)
    keys = g.recurrence.keys(k, 4)
    q1 = g.recurrence.keys(q[:, -1], 4) / 8**0.5
    old = keys[:, -2, ..., None] * dv[:, :, None, :] * beta[:, -2, :, None, None]
    state = old * rate[:, -1, :, None, None].exp()
    k1 = keys[:, -1, ..., None]
    state = state - k1 * (state * k1).sum(-2, keepdim=True) * beta[:, -1, :, None, None]
    y = (state * q1[..., None]).sum(-2)
    f = g.formula(q, k, rate, beta, dv, y)
    assert (f[:, 2] < 1e-10).all() and (f[:, 3:5] > f[:, 2:3]).all()


def test_undo_and_same_head_readout_equivalence_are_exact():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_conduit_gpu as g

    t.manual_seed(333)
    s = p.Study("conduit")
    rec = g.Recorder()
    rec.ids = p.selected(np.ones((4, 3, 32)) / 32)
    y = t.randn(4, 4098, 3).repeat(16, 1, 1)
    bank = g.a.directions([t.randn(2, 4096) for _ in range(4)])
    out, m = g.write(
        1,
        {"restore": 1},
        2,
        y,
        lambda k, x: k * x,
        study=s,
        basis=bank,
        group=0,
        layer=34,
        rec=rec,
    )
    assert out[0:4].equal(out[-4:]) and m[2, ..., 0].min() > 0
    data = out[:, 2:, :].transpose(-1, -2).contiguous()
    data[:, -1] = data[:, -2]
    z, damage = g.projections(s, data, rec.ids)
    assert (damage > 0).all()
    u = g.clamp(s, z)
    for left, right in p.REPLAY[s.key]:
        assert g.pack(u)[s.I[left]].equal(g.pack(u)[s.I[right]])
    data[12, -1, 0] += 1
    with pytest.raises(ValueError, match="independence"):
        g.projections(s, data, rec.ids)


def test_variants_restore_selected_columns_without_touching_other_columns():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_conduit_gpu as g

    t.manual_seed(334)
    s = p.Study("columns")
    rec = g.Recorder()
    rec.ids = p.selected(np.ones((4, 3, 32)) / 32)
    w = t.randn(2048, 4096, dtype=t.bfloat16)
    rec.weights = g.variants(w, w.clone(), rec.ids)
    x = t.randn(64, 2, 4096, dtype=w.dtype)
    y = g.linear(x, w)
    row = {}
    z = g.physical(s, x, y, rec, row)
    assert z[:, 0].equal(y[:, 0]) and z[:12].equal(y[:12])
    assert t.equal(
        g.heads(rec.weights["plus"])[:, :4], -g.heads(rec.weights["minus"])[:, :4]
    )
    assert g.pack(y)[13].ne(g.pack(z)[13]).any()
    assert rec.weights["back"].equal(w) and not rec.weights["off"][:, :512].any()
    with pytest.raises(ValueError, match="projection source"):
        g.variants(w, -w, rec.ids)
