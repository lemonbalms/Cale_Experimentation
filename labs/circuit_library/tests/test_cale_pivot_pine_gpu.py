"""Synthetic host, donor, mask and control checks for the residual decomposition."""

import pytest


def test_write_projection_is_not_counted_twice_and_both_ends_reconstruct():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_pine_gpu as g

    u = t.tensor([1.0, 0.0, 0.0, 0.0], dtype=t.float64)
    a = t.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=t.bfloat16)
    b = t.tensor([[7.0, 3.0, 8.0, 2.0]], dtype=t.bfloat16)
    w = t.tensor([[3.0, 1.0, 0.0, 2.0]], dtype=t.float64)
    parts, meta = g.partition(b.double() - a.double(), w, u)
    assert meta["projection"][0][:2] == [6.0, 3.0]
    assert parts.tolist() == [[[6, 0, 0, 0], [0, 1, 0, 2], [0, 0, 5, -4]]]
    assert g.subset(parts, 6).tolist() == [[0.0, 1.0, 5.0, -2.0]]
    forward = {k: x for k, x, e in g.targets(a, b, parts, u, "pulse")}
    reverse = {k: x for k, x, e in g.targets(b, a, -parts, -u, "pulse")}
    assert forward["constant"][0, 0] == 37 and reverse["constant"][0, 0] == -29
    assert forward["all"].equal(b) and reverse["all"].equal(a)
    for i in range(1, 7):
        assert forward[g.p.SUBSETS[i - 1]].equal(reverse[g.p.SUBSETS[6 - i]])
    with pytest.raises(ValueError, match="unit axis"):
        g.partition(w, w, u * 2)


def test_each_branch_reuses_only_its_own_input_or_output():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_pine_gpu as g

    a = {"z": t.tensor([1.0]), "write": t.tensor([4.0])}
    b = {"z": t.tensor([2.0]), "write": t.tensor([8.0])}
    v = g.splice(a, b)
    assert {k: z.item() for k, z in v.items()} == {"sum": 6, "mlp": 9, "both": 10}
    assert a["z"].item() == 1 and b["write"].item() == 8


def test_all_input_and_terminal_controls_preserve_endpoint_indexing():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_pine_gpu as g

    a = t.arange(4 * 16).view(4, 16).repeat(1, 512).to(t.bfloat16)
    u = t.zeros(8192, dtype=t.float64)
    u[0] = 1.0
    b = a + 2
    parts, _ = g.partition((b - a).double(), (b - a).double() * 0.5, u)

    def branch(v, _):
        return {"z": v, "write": v * 2}

    data = g.measure(
        a, b, parts, u, "natural", branch(a, None), branch, lambda y: y.tolist()
    )
    assert tuple(data) == g.p.SUBSETS
    for row in data.values():
        assert tuple(row["paths"]) == g.p.BRANCHES and len(row["gram"]) == 4
        for rec in row["paths"].values():
            assert tuple(rec["input_null"]) == tuple(rec["output_null"]) == g.p.SENSES
    assert data["all"]["paths"]["both"]["output"] == (b * 3).tolist()
    assert callable(g.old.alder.a.pack) and callable(g.old.alder.a.raw)
