"""CPU tensor tests with changing injection weights and a causal suffix."""

import pytest

torch = pytest.importorskip("torch")
from experiments.cale import limb_ops as ops
from experiments.cale import limb_paths as paths
from experiments.cale import limb_plan as p


def parts(value):
    return tuple(
        torch.full((1, 94, n), float(value + i), dtype=torch.bfloat16)
        for i, n in enumerate((256, 128, 2, 128, 2))
    )


def test_vary_each_realized_operand_independently_and_preserve_the_background():
    a = parts(1)
    b = parts(8)
    for x, y in zip(a, b, strict=True):
        y[:, :55] = x[:, :55]
    x, y = ops.join(a), ops.join(b)
    z = paths.factorial(x, y, a, b, parts(2)[0], {})
    assert torch.equal(z["u0"], x) and torch.equal(z["t31"], y)
    for m in range(32):
        r, att, ag, expert, eg = [(b if m & (1 << i) else a)[i] for i in range(5)]
        mixed = (
            r + att.repeat(1, 1, 2) * ag.repeat_interleave(128, -1)
        ) + expert.repeat(1, 1, 2) * eg.repeat_interleave(128, -1)
        assert torch.equal(z[f"u{m}"][:, 55], mixed[:, 55])
        assert torch.equal(z[f"u{m}"][:, 56:], x[:, 56:])
        if m in p.CUTS:
            assert torch.equal(z[f"t{m}"][:, 55], mixed[:, 55])
            assert torch.equal(z[f"t{m}"][:, 56:], y[:, 56:])
    for key, ref in (("pass", x), ("cut", y)):
        assert torch.equal(z[key + ".undo"], ref)
        for tag, pos in (("v", 62), ("w", 69)):
            assert (z[key + "." + tag] != ref).any(-1).nonzero().tolist() == [[0, pos]]
    with pytest.raises(ValueError):
        ops.select(a, b, 32)


def test_attention_intervention_skips_u_and_cancels_without_a_persistent_hook(
    monkeypatch,
):
    layer = torch.nn.Module()
    layer.linear_attn = torch.nn.Identity()
    x, y = parts(1)[1], parts(8)[1]

    def forward(module, meta, inputs):
        return module.linear_attn(inputs) * 2

    monkeypatch.setattr(paths.st, "forward", forward)
    z = paths.suffix(layer, {}, x, y, False)
    assert torch.equal(z[:, :56], x[:, :56] * 2)
    assert torch.equal(z[:, 56:], y[:, 56:] * 2)
    assert torch.equal(paths.suffix(layer, {}, x, y, True), x * 2)
    assert torch.equal(layer.linear_attn(x), x)
    assert not layer.linear_attn._forward_hooks
