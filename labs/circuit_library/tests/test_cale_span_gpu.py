"""Check causal splices with small CPU tensors, independently of the model."""

import pytest

torch = pytest.importorskip("torch")
from experiments.cale import span_gpu as g
from experiments.cale import span_plan as p


def sample():
    a = torch.arange(8 * 94 * 32, dtype=torch.float32).reshape(8, 94, 32)
    a = (a.remainder(17) - 8).bfloat16()
    a[:, :-40] = a[0:1, :-40].clone()
    return a


def test_layer23_edits_change_only_the_registered_rows_and_locations():
    x = sample()
    edits, y = g.edits(x)
    assert torch.equal(y, x[[1, 0, 3, 2, 5, 4, 7, 6]])
    for k, pos in (
        ("lb", p.L + p.B),
        ("ls", p.L + p.S),
        ("lr", p.L + p.R),
        ("lo", p.L + p.OTHER),
        ("ld", p.L + p.D),
        ("full", list(range(-40, 0))),
    ):
        target = x.clone()
        target[:, pos] = y[:, pos]
        assert torch.equal(target, edits[k])
    x[1, 1, 0] += 3
    with pytest.raises(ValueError, match="prefix"):
        g.edits(x)


def test_controls_are_conditional_on_letter_only_and_restore_every_score():
    x = sample()
    edits, y = g.edits(x)
    log = {}
    for cut, pos in (("j", p.J), ("r", p.R)):
        real, *controls = g.controls(edits["l"], y, pos, log, cut + ".edit")
        assert torch.equal(real, edits["l" + cut])
        for z in controls:
            assert torch.equal(z[:, p.L], y[:, p.L])
            diff = (z - edits["l"]).float()
            assert torch.equal(
                diff.norm(dim=-1), (real - edits["l"]).float().norm(dim=-1)
            )
        a = edits["l"] + 1
        b = real + 2
        data = g.paths(a, b, cut, pos, log)
        for k, ref in (("rescue", b), ("revert", a)):
            assert torch.equal(data[cut + "." + k], ref)
        remain = sorted(set(range(-94, 0)) - set(pos))
        for k, v, w in (("block", a, b), ("keep", b, a)):
            assert torch.equal(data[cut + "." + k][:, pos], v[:, pos])
            assert torch.equal(data[cut + "." + k][:, remain], w[:, remain])
    g.data.audit([log] * 64)
