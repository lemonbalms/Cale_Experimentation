"""Check the interventions on synthetic states before the model pass."""

import json

import pytest

from experiments.cale import pivot_funnel as p


def test_stems_and_replays_are_separate():
    base = p.prev.prev.prev.prev.prev.prev

    def groups(seeds):
        return {frozenset(w) for s in seeds for pair in base.variants(s) for w in pair}

    g = groups(p.stems())
    assert len(g) == 768 and g.isdisjoint(groups(p.prev.stems() + p.prev.prev.stems()))
    assert p.spec() == json.loads((p.ROOT / "pivot-funnel-inputs.json").read_bytes())
    assert [p.ROWS[j] for j in p.REPEAT] == [
        (1, n) for n in (1, 3, 9, 11, 13, 15, 21, 23)
    ]


def test_masks_and_suffix_counts():
    assert len(set(p.ARMS)) == 139 and len(set(p.OLD)) == 31
    assert len(p.SETS) == 7
    for k, positions in p.SETS.items():
        assert p.MASKS["p" + k] == (positions, (6, 7))
        assert p.MASKS["c" + k] == (positions, (14, 15))
    assert list(p.CALLS[34:]) == [192, 2576, 2648, 3224, 3928, 4632]
    assert sum(k.endswith("Only") for k in p.ARMS) == 14


def test_intervention_keeps_raw_output_and_gain_distinct(monkeypatch):
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from experiments.cale import pivot_funnel_gpu as g

    torch.set_num_threads(1)

    class Attention(torch.nn.Module):
        def forward(self, x):
            return 2 * x, None

    layer = SimpleNamespace(
        layer_type="full_attention",
        self_attn=Attention(),
        mlp_hyper_connection=torch.nn.Identity(),
        mlp=torch.nn.Identity(),
    )

    def forward(layer, b, x):
        a = layer.mlp_hyper_connection(x + layer.self_attn(x)[0])
        return a + 2 * layer.mlp(a)

    monkeypatch.setattr(g.st, "forward", forward)
    x = torch.ones(64, 64, 1)
    obs = {}
    assert (g.hooked(layer, None, x, watch=obs) == 9).all()
    for key, expected in [("Att", 12), ("Mlp", 12), ("Mid", 9)]:
        a = g.hooked(layer, None, 2 * x, edit=(key, obs[key][:, -1:]))
        assert (a[:, :63] == 18).all() and (a[:, 63] == expected).all()
    assert (forward(layer, None, 2 * x) == 18).all()


def test_sum_rounds_once_and_preserves_original():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_funnel_gpu as g

    v = torch.ones(3, 64, 8, dtype=torch.bfloat16)
    donor = torch.full_like(v, 512)
    actual = g.add(donor, v, donor)
    assert actual.equal(v) and not (donor + v - donor).equal(v)
    q = g.inject(v, donor[:, -6:])
    assert q[:, :58].equal(v[:, :58]) and q[:, 58:].equal(donor[:, 58:])
    assert (v == 1).all()
    with pytest.raises(ValueError, match="suffix"):
        g.inject(v, donor[:, -7:])


@pytest.mark.parametrize("replay", [False, True])
def test_entire_suffix_runs_in_both_layouts(monkeypatch, replay):
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from experiments.cale import pivot_funnel_gpu as g

    torch.set_num_threads(1)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda v: v)

    # Small CPU model. Keep the 64x64 hooks and pre-projection coordinates.
    class Attention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.o_proj = torch.nn.Identity()

        def forward(self, x):
            v = self.o_proj(x.expand(-1, -1, 4096))
            return v[:, :, :1] * 0.05, None

    layer = SimpleNamespace(
        layer_type="full_attention",
        self_attn=Attention(),
        mlp_hyper_connection=torch.nn.Identity(),
        mlp=torch.nn.Identity(),
    )
    calls = []

    def forward(layer, b, x):
        calls.append(1)
        a = layer.mlp_hyper_connection(x + layer.self_attn(x)[0])
        return a + layer.mlp(a) * 0.2

    monkeypatch.setattr(g.st, "forward", forward)

    def project(layer, b, x, z, clean, edited, repeat):
        # The true Cartesian head masks are tested separately on a small batch.
        for k in ("all", "allOff") if repeat else (*p.MASKS, "allOff", "pOff"):
            yield k, forward(layer, b, x if k != "allOff" else z)

    monkeypatch.setattr(g, "heads", project)
    monkeypatch.setattr(
        g.capture, "labels", lambda *args: torch.tensor([[4, 6, 1]] * 64)
    )
    pair = []
    for j in (0, 1):
        x = torch.ones(64, 64, 1)
        x[:, 18:] += j * 0.25
        pair.append(
            {
                "roll": x.roll(17, 0),
                "b": ({}, {}),
                "states": {"clean": x},
                "n": 32 + j if replay else j * 2,
            }
        )
    lm = SimpleNamespace(hyper_connection_mixer=torch.nn.Identity())
    head = torch.nn.Linear(1, 8, bias=False)
    with torch.inference_mode():
        for i in range(34, 40):
            calls.clear()
            g.evolve(layer, lm, head, i, pair, 0)
            assert len(calls) == 2 * p.calls(i, replay)
    for t in pair:
        assert len(t["out"]["scores"]) == len(p.OLD if replay else p.ARMS)
        assert len(t["out"]["scores"][0][0]) == 16


def test_cross_of_positions_and_head_ids():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_funnel_gpu as g

    a = torch.zeros(1, 64, 4096)
    b = torch.ones_like(a)
    for k, (positions, heads) in p.MASKS.items():
        v = g.old.patch_heads(a, b, p.MASKS[k]).reshape(64, 16, 256)
        assert v.sum() == len(positions) * len(heads) * 256
        assert all(v[i, h].min() == 1 for i in positions for h in heads)
