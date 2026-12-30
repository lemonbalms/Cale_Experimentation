"""Check the path labels at each mixer input and verify the independent corners."""

import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_quince_gpu as g


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_held_input_and_independent_gate(dtype):
    torch.manual_seed(529)
    torch.set_num_threads(1)

    def sample(*size):
        return (torch.randn(*size) * 0.4).to(dtype)

    weights = sample(32), sample(8, 32), sample(32, 8)
    matrix = sample(8, 6)
    head = sample(17, 8)

    def example():
        r = {
            "mid": sample(64, 6),
            "z": sample(64, 32),
            "gate": sample(64, 1),
            "routed": sample(64, 8),
            "mlp_gain": sample(64, 4),
        }
        r["shared"] = g.path.column.project(r["mid"], matrix)
        r["write"] = g.prior.palm.write(
            r["routed"], r["shared"], r["gate"], r["mlp_gain"]
        )
        return r

    host, sw = example(), example()
    baseline = matrix.clone()
    paths = g.corners(host, sw, matrix, 2)
    assert matrix.equal(baseline)
    assert paths["skip"].equal(sw["z"] + host["write"])
    assert paths["write"].equal(host["z"] + sw["write"])
    assert paths["joint"].equal(sw["z"] + sw["write"])
    x = paths["joint"]
    y = host["z"] + host["write"]
    x[0] = y[0]

    def mix(z):
        return g.mix.blend(*g.mix.parts(z, weights), weights[0])

    def raw(z):
        return torch.nn.functional.linear(z, head)

    def rotate(a, b):
        return {"plus": a, "minus": b}, None

    r = g.trace(x, y, weights, mix, raw, lambda a: a.tolist(), raw(mix(y)), rotate)
    assert len(r["scores"]) == 32
    assert all(r["scores"]["plus." + k] == r["scores"]["source"] for k in g.p.STATES)
    actual = g.mix_grid(g.mix.parts(x, weights), g.mix.parts(y, weights), weights)
    v, scale, gate = g.mix.parts(y, weights)
    before = x.double().view_as(v)
    step = v.double() - before
    held = (
        ((before**2).mean(-1, True) + (step**2).mean(-1, True) + 1e-6).rsqrt().float()
    )
    for group in g.p.GROUPS:
        alt = scale.clone()
        for i in map(int, group):
            alt[:, :, i] = held[:, :, i]
        new = g.path.prev.gate(v, alt, weights)
        for label, s, t in (
            ("direct", alt, gate),
            ("gate", scale, new),
            ("both", alt, new),
        ):
            restored = actual[label + group]
            assert g.mix.blend(v, s, t, weights[0]).equal(restored)
            assert restored[0].equal(actual["full"][0])
            assert not restored.equal(actual["full"])
    with pytest.raises(ValueError, match="full vocabulary"):
        g.trace(x, y, weights, mix, raw, lambda a: a.tolist(), raw(mix(y)) + 1, rotate)
