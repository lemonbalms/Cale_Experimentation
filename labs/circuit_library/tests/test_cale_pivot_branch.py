import numpy as np
import pytest

from experiments.cale import pivot_branch as p


def test_fixed_groups_cover_distinct_routes_and_fresh_panels():
    known = {frozenset(w) for g in p.PREVIOUS for w in g}
    new = {frozenset(w) for g in p.panels() for w in g}
    assert (len(known), len(new)) == (1752, 192) and known.isdisjoint(new)
    assert len(p.metadata(2)["words"]) == 128 and len(p.I) == 32
    with pytest.raises(ValueError, match="job"):
        p.metadata(3)

    def route(tag):
        return {(i, h) for i in range(20, 28) for h in p.heads(tag, i)}

    h, r = route("add.h"), route("add.rest")
    assert h == {(24, 3)} and len(r) == 15 and h.isdisjoint(r)
    assert h | r == route("add.pair") == route("cut.pair")
    assert route("match.h") == {(24, 2)}
    assert route("match.rest") | route("match.h") == route("add.near")
    for name in p.EDITS:
        assert route(name) == (set() if name == "zero.ref" else h)


def test_same_list_minimum_and_background_order():
    x = {
        k: {m: np.zeros((96, 2), int) for m in p.timing.METRICS.values()}
        for k in p.ARMS
    }
    x["add.h"]["other"][:48] = 1
    x["add.rest"]["other"][48:] = 1
    x["cut.h"]["other"][:60] = 1
    x["cut.rest"]["other"][36:] = 1
    x["post27"]["other"][:] = 1
    q = p.terms({"A": x, "B": x})
    assert len(q) == 128
    for name, expected in (
        ("add.both", 0),
        ("cut.both", 24),
        ("cut.overlap", 24),
        ("add.h", 48),
    ):
        assert q[f"A.{name}.1.wins"][0].sum() == expected


def test_head_column_and_conditional_rescue():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_branch_gpu as g

    donors, mask = g.layout(24, "cpu")
    assert mask[8].sum() == 7 and mask[8, 11:, 3].all()
    assert mask[10].sum() == 7 and mask[10, 11:, 15].all()
    assert mask[12].sum() == 14 and not mask[28].any()
    assert donors[8:12].tolist() == [1, 0, 1, 0]
    w = torch.eye(4)
    data = torch.ones(64, 26, 4)
    g.engine.pack(data)[[8, *range(18, 28), 29], :, 19:, 1] = 4
    weights = {"restore": w, "zero": w.clone(), "near": w.clone(), "random": w.clone()}
    weights["zero"][:, 1] = 0
    y, s = g.repair(g.engine.pack(data), data, weights, 8)
    assert s.shape == (2, 3, 3) and s[:, :, 2].abs().max() == 0
    assert (s[:, :, 1] == 1).all()
    assert (y[20, :, :19, 1] == 0).all() and (y[20, :, 19:, 1] == 4).all()
    assert (y[21, :, :19, 1] == 1).all() and (y[21, :, 19:, 1] == 0).all()
    assert (y[27, :, 19:, 1] == 1).all() and y[29].equal(y[8]) and y[28].equal(y[18])
    assert y[22, :, :19, 1].sum() == 56
    weights["restore"] = w * 2
    with pytest.raises(ValueError, match="archive projection"):
        g.repair(g.engine.pack(data), data, weights, 8)


def test_boundary_replays_detect_drift():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_branch_gpu as g

    x = torch.zeros(64, 26, 12)
    x[::2] = 1
    for i in range(15, 24):
        x = g.boundary(x, 8, i)
    assert not x[16].equal(x[18])
    x[38, 0, 0] += 1
    with pytest.raises(ValueError, match="repaired state"):
        g.boundary(x, 8, 24)
