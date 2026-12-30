import pytest

from experiments.cale import pivot_bypass as p


def test_codes_do_not_repeat_anchors_and_selection_uses_the_weakest_cell():
    rows = list(p.codes())
    assert len({k for k, v in rows}) == len({v for k, v in rows}) == len(rows) == 144
    assert {k for k, v in rows if v[2] is None} == {
        f"{a}.{b}" for a in (0, 1) for b in range(16)
    }
    assert p.best([[2.0] * 31 + [0.0], [1.0] * 32, [1.0] * 32, [-1.0] * 32]) == 1
    with pytest.raises(ValueError):
        p.best([[0.0] * 31] * 4)


def test_both_mlp_components_and_final_product_are_independently_selectable():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_bypass_gpu as g

    c = g.Circuit.__new__(g.Circuit)
    data = [
        {
            name: t.full((3, n), float(i + 1))
            for name, n in (("expert", 5), ("shared", 5), ("gate", 1), ("gain", 4))
        }
        for i in (0, 1)
    ]
    c.buffers = {1: data, 3: data}
    c.columns = {
        (a, b): t.full((3, 5), float(10 * a + b)) for a in (0, 1) for b in (0, 1)
    }
    assert [z[0, 0].item() for z in c.pieces(1, 3, 5)] == [2.0, 10.0, 2.0, 1.0]
    assert [z[0, 0].item() for z in c.pieces(1, 1, 5)] == [2.0, 1.0, 2.0, 1.0]
    assert c.component(0, 1, 10).shape == (3, 20)
    a = t.tensor([256.0], dtype=t.bfloat16)
    assert g.replay(a, [t.ones_like(a), -a]).item() == 0
    assert g.replay(a, [-a, t.ones_like(a)]).item() == 1
