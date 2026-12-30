"""Break a known interaction and verify the exact serial path on small tensors."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
study = pytest.importorskip("experiments.cale.pivot_plum_gpu")
m = study.path


def test_subsets_are_involutions_and_separable_inputs_add():
    x = torch.arange(128, dtype=torch.float64).view(8, 16)
    vals = [m.swap(x, k) for k in range(16)]
    for k, v in enumerate(vals):
        assert m.swap(v, k).equal(x)
        assert m.additive(vals, k).equal(v)
    assert vals[-1].equal(study.peer(x))
    assert not torch.tensor(m.depart(vals))[:, :, 1:].any()
    # The square of the sum has cross terms that the sum of the squares lacks.
    changed = [a.sum(1, keepdim=True).square() for a in vals]
    assert torch.tensor(m.depart(changed))[0, -1, 1] > 0


def test_weight_and_content_patches_are_distinct_and_reversible():
    torch.manual_seed(294)

    def proj(a, b):
        return torch.nn.Linear(a, b, bias=False)

    class Norm(torch.nn.Module):
        eps = 1e-6
        weight = torch.zeros(32)

        def forward(self, x):
            z = x.view(-1, 4, 8)
            return (
                z * torch.rsqrt(z.square().mean(-1, keepdim=True) + self.eps)
            ).flatten(1)

    mix = SimpleNamespace(
        hc_norm=Norm(),
        input_mix_weight_down=proj(32, 16),
        input_mix_weight_up=proj(16, 32),
    )
    expert = SimpleNamespace(
        gate_proj=proj(8, 6), up_proj=proj(8, 6), down_proj=proj(6, 8)
    )
    layer = SimpleNamespace(
        mlp_hyper_connection=mix, mlp=SimpleNamespace(shared_expert=expert)
    )
    x = torch.randn(64, 32)
    sources = []
    with torch.inference_mode():
        for i in range(16):
            z = m.swap(x, i)
            # Match the model's 64 x 64 projection grid before extracting the
            # readout tokens. A 64-row GEMM may round differently.
            norm = mix.hc_norm(z.repeat(64, 1))
            t = torch.nn.functional.silu(mix.input_mix_weight_down(norm) / 4)
            features = (
                (mix.input_mix_weight_up(t).sigmoid() * norm)
                .reshape(4096, 4, 8)
                .mean(1)
            )
            a = torch.nn.functional.silu(expert.gate_proj(features))[:64]
            b = expert.up_proj(features)[:64]
            features = features[:64]
            sources.append(
                {"z": z, "feature": features, "act": a, "up": b, "mid": a * b}
            )
        base = sources[0]
        original = expert.down_proj(base["mid"].repeat(64, 1))[:64]
        base.update(
            routed=torch.zeros_like(original),
            gate=torch.zeros(64, 1),
            mlp_gain=torch.ones(64, 4),
            shared=original,
            write=(original / 2).repeat(1, 4),
        )
        route = m.Route(layer, proj(32, 8), base, [2, 5])
        rows, parts, cuts, geo = route.run(sources)
        assert set(parts) == set(study.p.ARMS_EXTRA) and tuple(cuts) == study.p.CUTS
        assert not parts["content"]["feature"].equal(parts["weights"]["feature"])
        assert rows[0]["state"].equal(x + base["write"])
        assert cuts["product"]["product"].equal(
            m.additive([v["product"] for v in rows], 15).float()
        )
        assert torch.tensor(geo["actual"]["input"]).shape == (64, 11, 3)
        sources[-1]["feature"].zero_()
        with pytest.raises(ValueError, match="operands"):
            route.run(sources)
