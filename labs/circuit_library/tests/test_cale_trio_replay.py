"""Rebuild historical score vectors and compare projections layer by layer."""

from types import SimpleNamespace

import pytest

from experiments.cale import trio_replay as r


def test_replay_requires_both_earlier_experiments():
    seed = next(iter(r.PANELS))
    rows, src = r.reference(r.ROOT, seed, 0)
    assert len(src) == 2
    rec = {
        "seed": seed,
        "job": 0,
        "blocks": list(range(0, 24, 3)),
        "rules": r.lab_plan.digest(r.RULES),
        "sources": src,
        "scores": rows,
    }
    r.validate(seed, 0, rec, (rows, src))
    for key in ("pass.vv", "cut.kk", "route.drop.35", "route.pass.three"):
        bad = [rows[0] | {key: [0] * 4}, *rows[1:]]
        with pytest.raises(ValueError, match="history replay"):
            r.validate(seed, 0, rec | {"scores": bad}, (rows, src))


def test_cached_projection_donors_agree_with_per_path_hooks(monkeypatch):
    torch = pytest.importorskip("torch")
    from experiments.cale import trio_attention as m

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
        module = layer.self_attn
        k = module.k_proj(h)
        v = module.v_proj(2 * h)
        return h + module.o_proj((k + v).cumsum(1) * 0.01)

    monkeypatch.setattr(m.st, "forward", forward)
    x = torch.zeros(1, 94, 2)
    y = x.clone()
    y[:, 55] = 1
    cached = m.Transfers(x, y, {}, r.PATHS, (27, 31))
    reference = m.head.Projection(x, y, {})
    for i in range(25, 40):
        cached.advance(i, layer)
        reference.advance(i, layer)
    for tag, h in cached.finish().items():
        mode, key = tag.split(".")
        assert torch.equal(h, reference.states[mode][r.duet_read.PATHS[key]])
