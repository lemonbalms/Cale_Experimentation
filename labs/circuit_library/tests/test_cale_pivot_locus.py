import pytest

from experiments.cale import pivot_locus as p


def test_fixed_means_and_new_contexts():
    assert (
        p.frozen()["plan"]
        == "25fdca5e6b3a8fa547f6ea7c14cd6835d90b1a3f7b7c01bbf3cfe610132a72fb"
    )
    ref = p.prior.samples()
    cal, *panels = p.samples()
    assert cal == ref[0]
    old = {frozenset(a[:3]) for panel in ref for a, b in panel}
    assert len(old) == 256
    for panel in panels:
        assert len(panel) == 96
        for j, (a, b) in enumerate(panel):
            assert a[:3] == b[:3] and a[3] + b[3] == p.PAIRS[j // 24]
            assert set(a[:3]) & set("WXYZ") and not set(a[:3]) & set("".join(p.PAIRS))
            assert frozenset(a[:3]) not in old
            old.add(frozenset(a[:3]))
    assert len(old) == 448
    for layer in p.LAYERS:
        edits, pairs = p.conditions(layer)
        control = [k + "." + c for k, _ in pairs for c in p.CONTROL]
        assert len(set(edits + control)) == 10 and not set(edits) & set(control)
        assert ("focus" in edits) == (layer == 34)


@pytest.mark.parametrize("layer", [34, 37])
def test_no_paired_activation_and_only_predeclared_locations(layer):
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_locus_gpu as g

    t.manual_seed(216)
    basis = g.a.directions([t.randn(2, 96) for _ in range(4)])
    y = t.randn(4, 98, 7).repeat(16, 1, 1)

    def conv(op, x):
        return x + op * x.roll(1, -1)

    def apply(x, restore=1):
        return g.intervene(
            1,
            {"lag1": 0, "restore": restore},
            2,
            x,
            conv,
            basis=basis,
            group=0,
            layer=layer,
        )

    out, primary, before, after = apply(y)
    assert primary.shape == (5, 2, 2, 4) and before.shape == after.shape == (6, 2, 2, 5)
    g.a.validate(out.transpose(1, 2))
    v = g.a.pack(out)[:, :, :, 2:, -2]
    assert t.equal(v[0], v[-1])
    d, _, m = (s[0] for s in basis)
    edits, pairs = p.conditions(layer)
    z = g.a.pack(y)[0, :, :, 2:, -2]
    for k in edits:
        assert t.allclose(g.a.dot(v[p.I[k]] - z, d), m.flip(0)[:, None], atol=3e-6)
    assert t.allclose(g.a.dot(v[p.I["self"]] - z, d), m[:, None], atol=3e-6)
    assert v[p.I["rest" if layer == 34 else "focus"]].equal(v[0])
    for k, src in pairs:
        for tag in p.CONTROL:
            delta = v[p.I[k + "." + tag]] - v[0]
            assert g.a.dot(delta, d).abs().max() < 5e-6
            assert t.allclose(g.norm(delta), g.norm(v[p.I[src]] - v[0]), atol=5e-6)
    changed = g.a.pack(y.clone())
    changed[:, 1, :, :, -3] += 10
    assert g.a.pack(out)[:, 0].equal(g.a.pack(apply(changed.flatten(0, 2))[0])[:, 0])
    # The all-layers arm has an independent incoming state after layer 32.
    advanced = g.a.pack(y.clone())
    advanced[p.I["all"], ..., -2] += 1
    g.a.validate(apply(advanced.flatten(0, 2))[0].transpose(1, 2))
    with pytest.raises(ValueError, match="restore"):
        apply(y, 0)


def test_small_bf16_control_uses_valid_support():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_locus_gpu as g

    base = t.ones((1, 4096), dtype=t.bfloat16)
    base[:, ::2] = 0.001
    d = t.zeros(4096)
    d[1] = 1
    axis = t.ones_like(base, dtype=t.float32)
    axis[:, 1] = 0
    goal = (0.2 * d)[None, :]
    fixed, before, after = g.matched(base, axis, goal, d)
    assert abs(before[0, 1] - 0.2) > 0.03 * 0.2
    assert abs(after[0, 1] - 0.2) <= 0.03 * 0.2
    assert after[0, 2] == 0 and fixed[0, 1] == 1
