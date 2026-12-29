"""Run all branch assembly tests without a GPU or a checkpoint."""

import pytest

torch = pytest.importorskip("torch")

from experiments.cale import write24_gpu as g
from experiments.cale import write24_plan as p


def test_capture_realized_gate_and_cleanup_including_failures(monkeypatch):
    class Gate(torch.nn.Module):
        def forward(self, x):
            return (
                x[..., :4],
                x,
                torch.ones(*x.shape[:-1], 2, device=x.device, dtype=x.dtype),
            )

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer_type = "linear_attention"
            self.ple = None
            self.attn_hyper_connection = Gate()
            self.mlp_hyper_connection = Gate()
            self.linear_attn = torch.nn.Tanh()
            self.mlp = torch.nn.SiLU()

        def forward(self, x):
            u, r, a = self.attn_hyper_connection(x)
            mid = r + g.write(self.linear_attn(u), a)
            u, r, w = self.mlp_hyper_connection(mid)
            return r + g.write(self.mlp(u), w)

    layer = Block()
    monkeypatch.setattr(g.st, "forward", lambda block, b, h: block(h))
    x = torch.randn(8, 5, 8).to(torch.bfloat16)
    where = [0, 1, 2, 3]
    z, parts = g.capture(layer, {}, x, where)
    assert torch.equal(z, layer(x))
    assert torch.equal((parts[0] + parts[1]) + parts[2], z[:, where])

    def broken(block, b, h):
        block(h)
        raise RuntimeError("failure")

    monkeypatch.setattr(g.st, "forward", broken)
    with pytest.raises(RuntimeError, match="failure"):
        g.capture(layer, {}, x, where)
    assert all(not m._forward_hooks for m in layer.modules())


def test_do_not_reconstruct_increments_by_subtraction_or_reorder_bf16_adds():
    data = [
        torch.full((8, 2, 8), n, dtype=torch.bfloat16) for n in (256, 1, -256, 0, 3, 5)
    ]
    z = g.factorial(data[:3], data[3:])
    assert torch.all(z["m0"] == 0) and torch.all(z["m7"] == 8)
    assert not torch.equal(z["m0"], data[0] + (data[1] + data[2]))
    for i in range(8):
        r, a, e = (data[j + 3 * int(bool(i & (1 << j)))] for j in range(3))
        assert torch.equal(z[f"m{i}"], (r + a) + e)


def test_only_selected_sites_change_and_live_and_lock_do_not_share_storage():
    generator = torch.Generator().manual_seed(999)
    a, b, c, d, e = (
        torch.randn(8, 4, 32, generator=generator).to(torch.bfloat16) for _ in range(5)
    )
    idx = torch.arange(8) ^ 1
    donor = a[idx]
    r = a.clone()
    r[:, :2] = donor[:, :2]
    target = [1, 3]
    other = [2, 4]
    raw = torch.zeros((8, 6, 32), dtype=a.dtype)
    changed = raw.clone()
    raw[:, target + other] = (a + b) + c
    changed[:, target + other] = (r + d) + e
    arms, log = g.assemble(
        raw,
        changed,
        (a, b, c),
        (r, d, e),
        {"target": target, "other": other},
        donor[:, 2:],
    )
    assert set(arms) == set(p.ARMS) and max(v["error"] for v in log.values()) <= 1e-9
    assert torch.equal(arms["live.m0"], raw)
    assert torch.equal(arms["live.m7"][:, target], changed[:, target])
    assert torch.equal(arms["live.other"][:, other], ((donor + b) + c)[:, 2:])
    for k, v in arms.items():
        allow = other if k.endswith(".other") else target
        rest = [i for i in range(6) if i not in allow]
        assert torch.equal(v[:, rest], raw[:, rest])
    arms["live.m1"].zero_()
    assert torch.any(arms["lock.m1"]) and torch.any(arms["live.m7"])


def test_each_final_score_must_agree_even_if_choice_is_unchanged():
    base = torch.zeros((len(p.parent.KEYS), 8, 4))
    dense = torch.zeros((len(p.KEYS), 8, 4))
    g.check_scores(dense, base)
    dense[p.KEYS.index("lock.m0.fixed"), 4, 3] = -2
    with pytest.raises(ValueError, match="24 replay"):
        g.check_scores(dense, base)
