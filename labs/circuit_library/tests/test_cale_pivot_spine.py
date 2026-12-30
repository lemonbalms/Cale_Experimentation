import pytest

from experiments.cale import pivot_spine as p


def test_paths_cover_all_combinations():
    assert len(set(p.ARMS)) == len(p.ARMS) == 20
    assert p.arm("axis", 7) == "axis"


def test_clamp_preserves_bypass_and_live_components():
    torch = pytest.importorskip("torch")
    from contextlib import ExitStack
    from types import SimpleNamespace

    from experiments.cale import pivot_spine_gpu as g

    layer = SimpleNamespace(
        **{
            k: torch.nn.Identity()
            for k in (
                "attn_hyper_connection",
                "self_attn",
                "mlp_hyper_connection",
                "mlp",
            )
        }
    )
    ref = {}
    x = torch.ones(2, 3, 2)
    z = x + 2
    with ExitStack() as stack:
        g.hooks(stack, layer, ref, 7, True)
        layer.attn_hyper_connection((x, x, x))
        layer.self_attn((x, None))
        layer.mlp_hyper_connection((x, x, x))
        layer.mlp(x)
    for mask in range(8):
        with ExitStack() as stack:
            g.hooks(stack, layer, ref, mask, False)
            for bit, connection, module in [
                (2, layer.attn_hyper_connection, layer.self_attn),
                (4, layer.mlp_hyper_connection, layer.mlp),
            ]:
                original, bypass, gains = connection((z, z, z))
                value = module((z, None))[0] if bit == 2 else module(z)
                assert bypass.equal(z) and original.equal(z)
                assert value[:, :-1].equal(z[:, :-1])
                assert gains.equal(value)
                assert value[:, -1].equal((z if mask & bit else x)[:, -1])
    assert g.product(z[:, -1], x[:, -1]).shape == (2, 4)
