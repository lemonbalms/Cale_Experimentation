"""Verify every layer choice against an explicit non-branching recurrence."""

import json
from types import SimpleNamespace

import pytest

from experiments.cale import pivot_last_reads as p


def test_disjoint_prompts_and_masks():
    assert p.spec() == json.loads(
        (p.ROOT / "pivot-last-reads-inputs.json").read_bytes()
    )

    def letters(module):
        return {
            frozenset(w)
            for i in (0, 8, 12, 20)
            for row in module.Panel(0).words(i)
            for w in row
        }

    fresh = letters(p)
    assert len(fresh) == 384 and fresh.isdisjoint(letters(p.prev))
    assert len(p.ARMS) == len(set(p.ARMS)) == 198
    assert len(set(p.ROUTES.values())) == 86
    for x, y in p.ROUTES.values():
        assert (x ^ 63, y ^ 63) in p.ROUTES.values()
    assert p.CALLS[-1] == 200 * len(p.ROWS)


def test_every_route_uses_its_own_last_query(monkeypatch):
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_last_reads_gpu as g

    def compute(layer, b, x):
        z = x.clone()
        z[:, 63] = x[:, 63] * 3 + x[:, 61] * 5 + x[:, 62] * 11
        return z

    monkeypatch.setattr(g.st, "forward", compute)
    history = {}
    last = {name: 0 for name in p.ROUTES}
    for i in p.LEVELS:
        a = torch.zeros(1, 64, 1, dtype=torch.long)
        d = a.clone()
        d[:, 61] = i
        d[:, 62] = i + 1
        a[:, 63] = last["m0"]
        d[:, 63] = last["m63"]
        origin = {"native": a, "first": a, "second": d, "joint": d}
        expected = {k: compute(None, None, z) for k, z in origin.items()}
        history = g.routes(None, None, i, origin, expected, history)
        for name, (x, y) in p.ROUTES.items():
            last[name] = (
                3 * last[name]
                + 5 * i * ((x >> (i - 34)) & 1)
                + 11 * (i + 1) * ((y >> (i - 34)) & 1)
            )
    for bg in p.PAIRS:
        assert all(int(history[bg + "." + k].item()) == v for k, v in last.items())


def test_checkpoint_recovered_on_exception(monkeypatch):
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_last_reads_gpu as g

    ref = {k: torch.ones(512, 2) for k in ("k_proj", "v_proj")}
    a = SimpleNamespace(
        **{k: SimpleNamespace(weight=v.clone()) for k, v in ref.items()}
    )

    def fail(*_):
        assert all(getattr(a, k).weight.sum() == 512 for k in ref)
        raise RuntimeError("aborted")

    monkeypatch.setattr(g.g, "read", fail)
    with pytest.raises(RuntimeError, match="aborted"):
        next(
            g.parameters(
                SimpleNamespace(self_attn=a), None, {"native": None}, {}, {}, ref
            )
        )
    assert all(getattr(a, k).weight.equal(v) for k, v in ref.items())


def test_198_arms_no_leaks_and_live_suffix(monkeypatch):
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_last_reads_gpu as g

    torch.set_num_threads(1)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda v: v)

    class Q(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.ones(8192, 1)

        def forward(self, x):
            return x * self.weight.T

    class Att(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = Q()
            self.k_proj = torch.nn.Linear(1, 512, bias=False)
            self.v_proj = torch.nn.Linear(1, 512, bias=False)
            self.o_proj = torch.nn.Identity()

        def forward(self, x):
            q = self.q_proj(x)
            k = self.k_proj(x)
            v = self.v_proj(x * 2)
            signal = (
                q[:, :, 3584:3840]
                + q[:, :, 3840:4096]
                + (k + v).cumsum(1)[:, :, :256] * 0.01
            )
            a = self.o_proj(signal.repeat(1, 1, 16))
            return (a[:, :, 1792:1793],)

    att = Att()
    layer = SimpleNamespace(layer_type="indexed_attention", self_attn=att)
    calls = []

    def forward(layer, b, x):
        calls.append(1)
        return x + (layer.self_attn(x)[0] if i == 35 else x.cumsum(1) * 0.01)

    monkeypatch.setattr(g.st, "forward", forward)
    monkeypatch.setattr(
        g.capture, "labels", lambda *args: torch.tensor([[3, 2, 1]] * 64)
    )
    monkeypatch.setattr(g.capture.old, "raw", lambda lm, head, v: v * torch.arange(8))
    rows = []
    for j in (0, 2):
        x = torch.ones(64, 64, 1)
        x[:, 18:] += j * 0.125
        rows.append(
            {"n": j, "states": {"clean": x}, "roll": x.roll(17, 0), "b": ({}, {})}
        )
    w = {k: getattr(att, k).weight.clone() for k in ("k_proj", "v_proj")}
    with torch.inference_mode():
        for i in range(34, 40):
            calls.clear()
            g.evolve(layer, None, None, i, rows, 0, w)
            assert len(calls) == 2 * p.CALLS[i] // len(p.ROWS)
            for k, v in w.items():
                assert getattr(att, k).weight.equal(v)
    for row in rows:
        scores = dict(zip(p.ARMS, row["out"]["scores"], strict=True))
        for bg, (lo, hi) in p.PAIRS.items():
            assert scores[bg + ".m0"] == scores[lo]
            assert scores[bg + ".m63"] == scores[hi]
