"""Exercise all real intervention hooks and the recovery path on a small CPU layer."""

from types import SimpleNamespace

import pytest


def test_scoped_replay_across_all_paired_arms(tmp_path, monkeypatch):
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_routeatom_gpu as a

    g = a.g

    nn = t.nn

    class Hyper(nn.Module):
        def forward(self, x):
            return x[..., :4].contiguous(), x.clone(), x[..., -2:].sigmoid()

    class Experts(nn.Module):
        ex = None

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
        expected = run(obj, None, x)
        row = {}
        out = g.cross(
            obj,
            None,
            x,
            expected,
            h,
            [],
            [],
            tmp_path / "mean",
            row,
            [],
            tmp_path,
            0,
            p=a.p,
            extend=a.extend,
        )
        assert obj.mlp.calls + 2 == a.p.CALLS[38] // a.p.N
        assert set(out) == (set(a.p.ARMS) - {"native", "clean"}) | {"high"}
        assert op.weight.equal(src) and run(obj, None, x).equal(expected)
        assert out["8"].equal(out["high.p2"]) and out["reinstall"].equal(out["15"])
        assert set(row["routers"]) == set(a.p.BASE) | set(a.p.RULES)
        for k in a.p.LOCAL + a.p.FACTORS:
            assert out[k].equal(out["heads.weights"])
        for rule in a.p.RULES:
            assert out[rule + ".ids"].equal(out[rule + ".expert"])
            assert out[rule + ".weights"].equal(out[rule + ".fixed"])
