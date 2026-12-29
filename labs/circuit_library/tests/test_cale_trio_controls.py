"""Check both backgrounds, all source histories, and post-cast K/V controls."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from experiments.cale import trio_paths as m


def test_projection_controls_only_replace_the_requested_signal():
    gen = torch.Generator().manual_seed(3900)

    def raw():
        return {
            k: torch.randn(1, 256, generator=gen).to(torch.bfloat16) for k in ("k", "v")
        }

    x, y, w = raw(), raw(), raw()
    log = {}
    controls = m.controls(27, "pass", x, y, w, log)
    assert set(controls) == set("acwACW")
    for key, (values, tag) in controls.items():
        assert tag == ("v" if key.islower() else "k") and set(values) == {tag}
        assert values[tag].shape == x[tag].shape and values[tag].dtype == x[tag].dtype
        assert not torch.equal(x[tag], values[tag])
        assert max(abs(v - 1) for v in log["pass.27." + tag]["ratio"]) < 0.02
    with pytest.raises(ValueError, match="control signal"):
        m.variants(x["k"], x["k"], w["k"])


def test_three_layer_identity_covers_both_slots_and_control_paths(monkeypatch):
    g = torch.Generator().manual_seed(3728)
    x = torch.randn(1, 94, 128, generator=g)
    y = x.clone()
    w = x.clone()
    for h in (y, w):
        h[:, 55] = torch.randn(128, generator=g)
    layer = SimpleNamespace(
        ple=None,
        layer_type="indexed_attention",
        self_attn=SimpleNamespace(
            k_proj=torch.nn.Identity(),
            v_proj=torch.nn.Identity(),
            o_proj=torch.nn.Identity(),
        ),
    )

    def forward(layer, info, h):
        a = layer.self_attn
        k = a.k_proj(h)
        v = a.v_proj(h * 2)
        return h + a.o_proj((k + v).cumsum(1) * 0.001)

    monkeypatch.setattr(m.st, "forward", forward)
    anchors = {"0": x, "1": y}
    branches = [
        m.branch(anchors, {}, m.p.PRIMARY, m.p.PROJECTIONS),
        m.branch(anchors, {}, m.p.SECOND, m.p.CORE),
        w,
    ]
    logs = {}
    for i in range(25, 40):
        m.advance(branches, layer, i, {"0": {}, "2": {}}, logs)
    states = m.finish(branches)
    assert len(logs) == 14 and set(states) == set(m.p.ARMS) - set(m.p.INPUTS)
    for tag in m.p.MODES:
        for prefix in ("", "second."):
            assert torch.equal(
                states[prefix + tag + ".triple"], states[prefix + tag + ".proj.bbb"]
            )
    assert not any(
        a._forward_hooks or a._forward_pre_hooks for a in vars(layer.self_attn).values()
    )
