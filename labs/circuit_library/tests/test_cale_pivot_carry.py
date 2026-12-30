from types import SimpleNamespace

import pytest

from experiments.cale import pivot_carry as p


def test_fixed_letter_reservoir_is_fresh_and_cue_is_locked():
    assert (
        p.frozen()["plan"]
        == "530cd0006a71e8bf1fe0ad0c2ee62eca59a1ab6708b4688f5410aa81d9face3f"
    )
    old, seen = p.history()
    for panel in p.PLAN["panels"]:
        assert len(panel) == 96
        for words in panel:
            stem = words[0][:3]
            assert frozenset(stem) not in seen
            seen.add(frozenset(stem))
            assert words == [stem + c for c in "WXYZ"]
            for w in words:
                assert len(set(w)) == 4 and frozenset(w) not in old
                old.add(frozenset(w))
    for j in range(3):
        assert (
            p.Study("target").metadata(j)["pairs"]
            == p.Study("control").metadata(j)["pairs"]
        )


def test_actual_writes_reconstruct_and_clamp_in_order_and_remove_hooks():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_carry_gpu as g

    class Gate(t.nn.Module):
        def forward(self, x):
            return x, x, t.ones(64, 2, 4)

    class Update(t.nn.Module):
        def forward(self, x):
            return x[..., :2] * 2

    layer = SimpleNamespace(
        layer_type="linear_attention",
        attn_hyper_connection=Gate(),
        linear_attn=Update(),
        mlp_hyper_connection=Gate(),
        mlp=Update(),
    )
    h = (t.arange(64) + 1).float()[:, None, None].expand(64, 2, 8).clone()

    def run():
        u = layer.linear_attn(layer.attn_hyper_connection(h)[0])
        x = h + u.repeat(1, 1, 4)
        value, residual, gain = layer.mlp_hyper_connection(x)
        v = layer.mlp(value)
        return residual + (v.unsqueeze(-2) * gain.unsqueeze(-1)).flatten(-2)

    before = run()
    row = {}
    result = g.patch_layer(layer, h, 35, row, run)
    for n in range(64):
        k = n // 4
        a = (n % 4 if 4 <= k < 10 else n) + 1
        v = n + 1 + 2 * a
        expected = v + 2 * (3 * (n % 4 + 1) if k in (4, 5, 6, 10, 11, 12) else v)
        assert (result[n, -1] == expected).all()
    assert result[:, 0].equal(before[:, 0]) and run().equal(before)
    with pytest.raises(ValueError, match="MLP operands"):
        g.patch_layer(layer, h, 35, {}, lambda: run() + 1)
    assert run().equal(before)
    with (
        layer.mlp_hyper_connection.register_forward_hook(
            lambda mod, args, output: (output[0], output[1] + 1, output[2])
        ),
        pytest.raises(ValueError, match="MLP residual"),
    ):
        g.patch_layer(layer, h, 35, {}, run)


def test_projection_restores_selected_checkpoint_and_cuts_first_donor():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_carry_gpu as g

    t.manual_seed(350)
    x = t.randn(4, 2, 4096, dtype=t.bfloat16).repeat(16, 1, 1)
    w = t.randn(2048, 4096, dtype=x.dtype)
    rec = SimpleNamespace(weights=g.prior.variants(w, w.clone()))
    for ids in p.HEADS.values():
        edited = g.project((x,), ids)
        y = g.g.linear(edited[0], w)
        r = {}
        z = g.pack(g.restore(edited, y, rec, r, ids))
        assert z[0].equal(z[14]) and z[1].equal(z[13]) and z[0].equal(z[15])
        assert not z[0].equal(z[1])
        assert t.tensor(r["seed"]).min() > 0
        assert all(z[1:4].equal(z[j : j + 3]) for j in (4, 7, 10))
