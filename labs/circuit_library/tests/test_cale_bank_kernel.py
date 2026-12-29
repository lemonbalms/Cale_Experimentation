"""Small independent reference for the expert grid and token isolation."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from experiments.cale import bank_paths as edits
from experiments.cale.bank_kernel import grid


def test_grid_preserves_token_and_top_k_order_without_capacity_limits():
    g = torch.Generator().manual_seed(201)

    def sample(*shape):
        return torch.randn(*shape, generator=g, dtype=torch.float64)

    ex = SimpleNamespace(gu=sample(4, 10, 12), down=sample(4, 12, 5))
    x = sample(13, 12)
    idx = torch.tensor([[1, j % 2 + 2] for j in range(len(x))])
    actual = grid(ex, x, idx)
    for i, row in enumerate(x):
        for j, e in enumerate(idx[i]):
            gate, up = (ex.gu[e] @ row).chunk(2)
            ref = ex.down[e] @ (gate.sigmoid() * gate * up)
            torch.testing.assert_close(actual[i, j], ref)
    x[8:] = sample(5, 12)
    idx[8:] = torch.tensor([3, 0])
    assert torch.equal(actual[:8], grid(ex, x, idx)[:8])


def test_vector_uses_only_donor_letter_contrast_and_recipient_background():
    gen = torch.Generator().manual_seed(277)
    s = {str(k): torch.randn(1, 94, 80, generator=gen).bfloat16() for k in edits.p.ROWS}
    for a, b, n in edits.p.PREFIXES:
        s[str(b)][:, :n] = s[str(a)][:, :n]
    logs = {}
    edits.expand(s, 23, logs)
    assert torch.equal(s["same"][:, -39], s["8"][:, -39])
    assert torch.equal(s["other"][:, -39], s["9"][:, -39])
    v = s["9"][:, -39].float() - s["8"][:, -39].float()
    for arm, sign in (("delta", 1), ("minus", -1)):
        expected = s["l"].clone()
        expected[:, -39] = (expected[:, -39].float() + sign * v).bfloat16()
        assert torch.equal(expected, s[arm])
    s["delta"][:, -1] += 1
    s["lu"][:, -2] += 1
    edits.expand(s, 24, logs)
    assert torch.equal(s["d.u.rescue"], s["delta"])
    assert torch.equal(s["u.rescue"], s["lu"])
    assert torch.equal(s["d.u.revert"], s["l"])
    assert torch.equal(s["d.u.block"][:, -1], s["delta"][:, -1])
    assert torch.equal(s["d.u.keep"][:, -1], s["l"][:, -1])
