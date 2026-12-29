from types import SimpleNamespace

import pytest

from experiments.cale import pivot_headscan as p


def test_complete_screen_includes_empty_replay_controls():
    assert [v for block in p.BLOCKS for v in block if v] == list(p.ALL)
    assert len(p.ALL) == len(set(p.ALL)) == 224 and len(p.BLOCKS) == 21
    assert len(set(p.WORDS)) == 6 and len(p.inputs()["meta"]) == 2
    assert len({t for j in range(3) for t in p.tasks(j)}) == 252
    assert len(list(p.replay_pairs(20, 39))) == 15
    for i, n in p.HEADS.items():
        assert [
            h for b in range(21) for heads in p.schedule(i, b) for h in heads
        ] == list(range(n))
    with pytest.raises(ValueError, match="prerequisite"):
        p.require_trigger({"plan": "old"})


@pytest.mark.parametrize("i,block", [(20, 0), (23, 9), (27, 20)])
def test_preprojection_uses_only_named_columns_on_tail(monkeypatch, i, block):
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_headscan_gpu as g

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Identity()
            self.out_proj = self.proj
            self.o_proj = self.proj

        def forward(self, x):
            z = self.proj(x.cumsum(1))
            return (z, None) if i % 4 == 3 else z

    mod = Model()
    layer = SimpleNamespace(
        linear_attn=mod,
        self_attn=mod,
        layer_type="linear_attention" if i % 4 != 3 else "full_attention",
    )
    monkeypatch.setattr(g.st, "forward", lambda layer, b, h: mod(h))
    h = torch.zeros(64, 26, 4096)
    h[2:4, :8] = 2
    h[18::4, :8] = 2
    h[19::4, :8] = 2
    m = torch.zeros(11, 2)
    groups = p.schedule(i, block)
    out = g.step(layer, {"x": h}, h, 8, i, groups, m)
    out = out[0] if isinstance(out, tuple) else out
    normal = h.cumsum(1)
    assert out[:16].equal(normal[:16]) and out[:, :19].equal(normal[:, :19])
    assert (out[16:18, 19:] == 16).all() and (out[18:20, 19:] == 0).all()
    for j, ids in enumerate(groups):
        n = p.HEADS[i]
        a = 20 + 4 * j
        expected = torch.zeros(n)
        if ids:
            expected[list(ids)] = 16
        v = expected.repeat_interleave(4096 // n)
        assert (out[a : a + 2, 19:] == v).all()
        assert (out[a + 2 : a + 4, 19:] == 16 - v).all()
        assert (m[j] == len(ids) * 256).all()
    assert not mod._forward_hooks and not mod.proj._forward_pre_hooks


def test_unchanged_head_must_keep_its_anchor():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_headscan_gpu as g

    h = torch.arange(2 * 26 * 4, dtype=torch.float32).view(2, 26, 4).repeat(32, 1, 1)
    for i in range(15, 40):
        h = g.boundary(h, 8, i, g.indices(20, i))
    h[2 * p.I["add.4"], -1, 1] += 1
    with pytest.raises(ValueError, match="treatment"):
        g.boundary(h, 8, 39, g.indices(20, 39))
