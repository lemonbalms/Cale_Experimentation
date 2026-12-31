"""Input identity, path complement, write clamp and parameter rollback."""

import json
from types import SimpleNamespace

import pytest

from experiments.cale import pivot_crossroads as p


def test_disjoint_and_anchored():
    def groups(stems):
        return {
            frozenset(w)
            for s in stems
            for pair in p.prev.prev.prev.prev.prev.variants(s)
            for w in pair
        }

    assert p.spec() == json.loads(
        (p.ROOT / "pivot-crossroads-inputs.json").read_bytes()
    )
    here = groups(p.stems())
    assert len(here) == 768 and here.isdisjoint(
        groups(p.prev.stems() + p.prev.prev.stems())
    )
    for j, n in p.ROWS:
        assert p.Panel(j).words(n) == p.Panel(j).words(n ^ 2)
    assert len(p.ARMS) == len(set(p.ARMS)) == 96
    assert list(p.CALLS.values()) == [5, 63, 60, 60, 74, 98]


def test_omission_and_matched_complement():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_crossroads_gpu as g

    torch.set_num_threads(1)
    x = torch.zeros(2, 64, 4096)
    z = torch.ones_like(x)
    y = {k: g.patch_heads(x, z, m) for k, m in p.MASKS.items()}
    assert (y["line"] + y["rest"]).equal(y["early"])
    assert (y["lineCtrl"] + y["restCtrl"]).equal(y["other"])
    assert y["all"].sum() == 2 * 6 * 4096 and y["line"].sum() == 2 * 2 * 2048
    for h in range(16):
        delta = y["early" if h < 8 else "other"] - y[f"omit{h}"]
        assert (
            delta.sum() == 2 * 5 * 256
            and delta[:, 58:63, 256 * h : 256 * (h + 1)].all()
        )
    assert g.patch_heads(z, x, p.MASKS["all"])[:, :58].all()


def test_clamp_raw_outputs_separately(monkeypatch):
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_crossroads_gpu as g

    class Attention(torch.nn.Module):
        def forward(self, x):
            return 2 * x, None

    layer = SimpleNamespace(
        linear_attn=Attention(), mlp=torch.nn.Identity(), layer_type="linear_attention"
    )

    def forward(layer, b, x):
        a = x + layer.linear_attn(x)[0]
        return a + layer.mlp(a)

    monkeypatch.setattr(g.st, "forward", forward)
    watch = {}
    x = torch.ones(64, 64, 2)
    g.writes(layer, None, x, watch=watch)
    for key, expected in [("Att", 8), ("Mlp", 9)]:
        v = g.writes(layer, None, x * 2, clamp=(key, watch))
        assert (v[:, :63] == 12).all() and (v[:, 63] == expected).all()
    assert (forward(layer, None, x * 2) == 12).all()


def test_weight_block_exactly_restored_even_on_failure(monkeypatch):
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_crossroads_gpu as g

    w = torch.ones(2, 4096)
    layer = SimpleNamespace(self_attn=SimpleNamespace(o_proj=SimpleNamespace(weight=w)))
    monkeypatch.setattr(g.st, "forward", lambda *a: w.clone())
    for h in p.PARAM:
        y = g.knockout(layer, None, None, h, w.clone())
        assert (
            w.all()
            and y.sum() == 2 * (4096 - 256)
            and not y[:, 256 * h : 256 * (h + 1)].any()
        )

    def fail(*args):
        raise RuntimeError("test")

    monkeypatch.setattr(g.st, "forward", fail)
    with pytest.raises(RuntimeError, match="test"):
        g.knockout(layer, None, None, 7, w)
    assert w.all()
