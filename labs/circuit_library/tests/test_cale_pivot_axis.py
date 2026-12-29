import pytest

from experiments.cale import pivot_axis as p


def test_prefix_and_letter_sets_are_unseen():
    assert (
        p.frozen()["plan"]
        == "2986e6ee618d54b4d93c0cec0bf33d2c77fa725f98017088405794c5c3c41ed7"
    )
    past = {frozenset(w) for g in p.PAST for w in g}
    assert len(past) == 6552
    prefixes = set()
    for i, batch in enumerate(p.samples()):
        size = 16 if not i else 24
        assert len(batch) == size * 4
        for k, (a, b) in enumerate(batch):
            assert a[:3] == b[:3] and a[-1] + b[-1] == p.PAIRS[k // size]
            assert not set(a[:3]).intersection("".join(p.PAIRS))
            assert set(a[:3]).intersection("WXYZ")
            assert frozenset(a[:3]) not in prefixes
            prefixes.add(frozenset(a[:3]))
            for w in (a, b):
                assert len(set(w)) == 4 and frozenset(w) not in past
                past.add(frozenset(w))
    assert len(past) == 7064 and len(prefixes) == 256
    for j in range(3):
        assert p.metadata(j)["pairs"] == [batch[j::3] for batch in p.samples()[1:]]


def test_causal_edit_on_frozen_toy_filter():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_axis_gpu as g

    torch.manual_seed(391)

    def conv(s, x):
        return x + s * x.roll(1, -1)

    ops = {"lag1": 0.0, "restore": 1.0}
    bank = []
    for i in range(4):
        y = torch.randn(64, 34, 8)
        g.pack(y)[:, 0, 1, i + 2, -3] += 4
        original = g.fit(1.0, ops, 2, y, conv, bank=bank)[0]
        assert original.equal(conv(1.0, y))
        expect = g.pack(y)[:, :, 1, 2:, -3].mean(0)
        assert torch.allclose(bank[-1], expect, atol=1e-6)
    basis = g.directions(bank)
    d, _, means = [x[2] for x in basis]
    y = torch.randn(4, 34, 8).repeat(16, 1, 1)

    def edit(arg, ops=ops):
        return g.intervene(1.0, ops, 2, arg, conv, basis=basis, group=2)

    out, measure, ctrl = edit(y)
    assert measure.shape == (2, 2, 6) and ctrl.shape == (8, 2, 2, 4)
    g.validate(out.transpose(1, 2))
    v = g.pack(out)[:, :, :, 2:, -2]
    clean = v[0]

    def value(key):
        return v[p.I[key]]

    residual = g.pack(y)[0, :, :, 2:, -2]
    assert torch.allclose(
        value("full") - residual, g.pack(y)[0, :, :, 2:, -3].flip(0), atol=1e-6
    )
    assert torch.allclose(
        value("minus") + value("only") - clean, value("full"), atol=1e-6
    )
    for name, ref in (
        ("erase", means.mean()),
        ("refill", means[:, None]),
        ("preset", means.flip(0)[:, None]),
    ):
        assert torch.allclose(g.dot(value(name) - residual, d), ref, atol=2e-6)
    changed = g.pack(y.clone())
    changed[:, 1, :, :, -3] += 100
    out2 = g.pack(edit(changed.flatten(0, 2))[0])
    for name in ("preset", "refill", "erase"):
        assert g.pack(out)[p.I[name], 0].equal(out2[p.I[name], 0])
    assert not g.pack(out)[p.I["full"], 0].equal(out2[p.I["full"], 0])
    with pytest.raises(ValueError, match="lag deletion"):
        edit(y, ops | {"lag1": 1.0})
    with pytest.raises(ValueError, match="restoration"):
        edit(y, ops | {"restore": 0.0})
