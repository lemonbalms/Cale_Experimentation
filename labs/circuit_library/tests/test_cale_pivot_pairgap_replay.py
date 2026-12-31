"""Exercise all real intervention hooks and the recovery path on a small CPU layer."""

from types import SimpleNamespace

import pytest


def test_two_layers_and_additive_full_vocabulary(monkeypatch):
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_pairgap_gpu as a

    g = a.g
    t.set_num_threads(1)

    nn = t.nn

    class Hyper(nn.Module):
        def forward(self, x):
            return x[..., :4].contiguous(), x.clone(), x[..., -2:].sigmoid()

    class Experts(nn.Module):
        ex = SimpleNamespace(gu=t.empty(256, 1))

        def forward(self, x, i, w):
            return x * w[:, :1]

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = Experts()
            self.shared_expert = nn.Identity()
            self.shared_expert_gate = nn.Linear(4, 1, bias=False)
            self.calls = 0

        def forward(self, y):
            self.calls += 1
            v = y.view(-1, 4)
            ids = t.arange(8).expand(len(v), 8)
            routed = self.experts(v, ids, v[:, :1].sigmoid().expand(-1, 8))
            extra = self.shared_expert(v) * self.shared_expert_gate(v).sigmoid()
            return (routed + extra).reshape_as(y)

    def run(layer, args, x):
        # Only the final read depends on the preceding row.
        source = x.clone()
        source[:, -1] += x[:, -2]
        y = layer.linear_attn.out_proj(source.repeat(1, 1, 512))
        v, r, gain = layer.mlp_hyper_connection(x + y)
        return r + (layer.mlp(v).unsqueeze(-2) * gain.unsqueeze(-1)).flatten(-2)

    monkeypatch.setattr(g.g.st, "forward", run)
    monkeypatch.setattr(g.tally, "fixed", lambda ex, x, i, w: x * w[:, :1])

    def mock_grid(ex, x, idx):
        out = t.zeros(len(x), 8, 4, dtype=x.dtype)
        out[:, 0] = x
        return out

    monkeypatch.setattr(a.bank_kernel, "grid", mock_grid)
    monkeypatch.setattr(t.Tensor, "cuda", lambda self: self)
    with t.inference_mode(), t.random.fork_rng(devices=[]):
        t.manual_seed(654)
        op = nn.Linear(4096, 8, bias=False).bfloat16()
        src = op.weight.clone()
        obj = SimpleNamespace(
            mlp=Block().bfloat16(),
            linear_attn=SimpleNamespace(out_proj=op),
            mlp_hyper_connection=Hyper(),
        )
        x = t.randn(64, 64, 8, dtype=t.bfloat16)
        h = x.clone()
        h[:, -2] += 1
        state = {}
        a.stage38(obj, None, x, h, state)
        assert obj.mlp.calls == 15
        assert set(state["paths"]) == set(a.p.CUTS + a.p.SITES[:4] + a.p.EXPERT) | {
            "one." + s for s in a.p.old.SLOTS
        }
        assert not t.tensor(state["changes"]).any()
        paths = a.stage39(obj, None, x, state)
        assert src.equal(op.weight)
        assert obj.mlp.calls == 62
        assert all(paths[k].equal(paths["member"]) for k in a.p.EXPERT)
        state["states"] = {"clean": x}
        lm = SimpleNamespace(hyper_connection_mixer=t.nn.Identity())
        head = nn.Linear(8, 99, bias=False).bfloat16()
        monkeypatch.setattr(a.p, "labels", lambda *args: [[33, 34, 35]] * 64)
        target = t.tensor
        monkeypatch.setattr(
            t,
            "tensor",
            lambda data, **kwargs: target(data, **(kwargs | {"device": "cpu"})),
        )
        a.output(lm, head, state, 0, 0, False, paths)
        out = state["out"]
        assert target(out["scores"]).shape == (48, 64, 14)
        assert target(out["dot"]).shape == (48, 64, 2)
        check = target(out["scores"])[1:4]
        plus = target(out["additive"])
        assert plus[:, [0, 9]].equal((check[1] + check[2] - check[0])[:, [0, 9]])
        assert tuple(out["distance"]) == a.p.SITES
