"""Transparent causal attention mock. Keys and values make different suffix writes."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from experiments.cale import duet_head as m


def test_raw_projection_replacement_matches_suffix_and_localizes_destinations(
    monkeypatch,
):
    def layer():
        return SimpleNamespace(
            ple=None,
            layer_type="indexed_attention",
            self_attn=SimpleNamespace(
                k_proj=torch.nn.Identity(),
                v_proj=torch.nn.Identity(),
                o_proj=torch.nn.Identity(),
            ),
        )

    block = layer()

    def run(module, b, h):
        attn = module.self_attn
        k = attn.k_proj(h)
        v = attn.v_proj(h * 2)
        return h + attn.o_proj((k + v).cumsum(1))

    monkeypatch.setattr(m.st, "forward", run)
    x = torch.zeros(1, 94, 1)
    y = x.clone()
    y[:, 55] = 1
    options = ["0", "k", "v", "b", "undo", *m.read.DESTINATIONS]
    result = m.apply(block, {}, x, y, options)
    for k, expected in (("0", 0), ("k", 1), ("v", 2), ("b", 3), ("undo", 0)):
        assert (result[k][:, 56:] == expected).all() and (result[k][:, :56] == 0).all()
    for key, ids in m.read.DESTINATIONS.items():
        expected = x.clone()
        expected[:, list(ids)] = 3
        assert torch.equal(result[key], expected)
    assert torch.equal(run(block, {}, x), x)
    assert all(
        not module._forward_hooks and not module._forward_pre_hooks
        for module in vars(block.self_attn).values()
    )
    model = m.Projection(x, y, {})
    for i in m.p.route.LAYERS:
        model.advance(i, block)
    for mode in m.read.DIRECTIONS:
        assert len(model.states[mode]) == len(m.read.PATHS)


def test_score_tampering_is_rejected_at_every_required_corner():
    earlier = {k: [0, 1, 2, 3] for k in m.read.EXPECT.values()}
    z = {k: [0, 1, 2, 3] for k in m.read.KEYS}
    m.read.replay(z, earlier)
    for k in m.read.EXPECT:
        with pytest.raises(ValueError, match="projection replay"):
            m.read.replay(z | {k: [1, 1, 2, 3]}, earlier)
