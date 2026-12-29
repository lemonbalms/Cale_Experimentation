import numpy as np
import pytest

from experiments.cale import pivot_pair as p


def test_unseen_lists_and_separate_native_and_joint_effects():
    past = {frozenset(w) for z in p.PAST for w in z}
    new = {frozenset(w) for z in p.panels() for w in z}
    assert len(past) == 2328 and len(new) == 192 and not new & past
    assert len(p.metadata(0)["words"]) == 128
    x = {
        tag: {k: np.zeros((96, 2)) for k in ("native", "gap", "other", "target_gap")}
        for tag in p.ARMS
    }
    x["pair"]["other"][:, 1] = 1
    x["first"]["other"][:17, 1] = 1
    for k in ("clean", "zero.prev", "zero.next"):
        x[k]["native"][:, 0] = 1
    x["zero.prev"]["native"][:3, 0] = 0
    terms = p.terms({"A": x, "B": x})
    assert terms["A.synergy.1.wins"][0].sum() == 79
    assert terms["A.native.zero.0.wins"][0].sum() == 93


def test_preprojection_edits_do_not_change_backgrounds():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_pair_gpu as g

    z = (
        torch.arange(2 * 7 * 128, dtype=torch.float)
        .reshape(2, 7, 128)
        .repeat(32, 1, 1, 1)
    )
    y = z[0].clone()
    z[5] += 1
    z[8:20] = z[5]
    g.combine(z, y + 3)
    for tag, k in p.CHOICES.items():
        ref = y + 1
        ref[:, list(k)] += 2
        assert z[p.I[tag]].equal(ref)
    assert z[p.I["swap"]][:, [1, 4]].equal(y.flip(0)[:, [1, 4]])
    assert z[p.I["neutral.prev"]][:, [0, 3]].equal(
        y[:, [0, 3]].mean(0).expand(2, -1, -1)
    )
    assert z[p.I["zero.next"]][:, [2, 5]].count_nonzero() == 0
    for i in [0, 31]:
        assert z[i].equal(y)
    z = torch.zeros(32, 2, 30, 8)
    z[p.I["pair"], :, [20, 23]] = 1
    a = np.asarray(g.control(z, 8))
    assert (a[:, :, 1] == 1).all() and (a[:, :, 2] == 0).all()
    assert z[p.I["move"]][:, [19, 22]].sum() == 32


def test_early_and_native_histories_separate():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_pair_gpu as g

    h = torch.randn(2, 32, 8).repeat(32, 1, 1)
    for i in range(24):
        g.boundary(h, 14, i)
        v = g.engine.pack(h)
        assert v[20:].equal(v[0].expand_as(v[20:]))
        assert v[8:20].equal(v[5].expand_as(v[8:20]))
