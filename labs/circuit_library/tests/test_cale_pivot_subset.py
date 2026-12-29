from types import SimpleNamespace

import numpy as np
import pytest

from experiments.cale import pivot_subset as p


def fake():
    return {
        "plan": p.lab_plan.digest(p.scan.PLAN),
        "selection": {
            str(i): {"selected": [0, 1], "matched": [2, 3], "random": [4, 5]}
            for i in p.scan.LAYERS
        },
    }


def test_frozen_membership_width_and_exclusion():
    z = fake()
    f = p.selection(z)
    assert len({frozenset(w) for g in p.PRECEDING + p.panels() for w in g}) == 1560
    assert len(p.metadata(1, z)["words"]) == 128
    assert [sum(len(p.heads(f, i, tag)) for i in p.scan.LAYERS) for tag in p.NAMES] == [
        224,
        16,
        16,
        16,
        208,
        12,
        4,
    ]
    z["selection"]["20"]["random"][0] = 0
    with pytest.raises(ValueError, match="distinct"):
        p.selection(z)


def test_joint_is_strict_even_when_both_active_endpoints_win():
    rows = {
        k: {m: np.zeros((96, 2), dtype=int) for m in ("other", "target_gap", "native")}
        for k in p.ARMS
    }
    rows["clean"]["native"][:, 1] = 1
    for name in ("full.add", "post27"):
        rows[name]["other"][:, 1] = 1
    assert p.joint(rows, 1).sum() == 96
    for i, name in enumerate(p.CELLS):
        rows[name]["other"][i, 1] ^= 1
    rows["clean"]["native"][8, 1] = 0
    assert p.joint(rows, 1).sum() == 87
    z = p.terms({"A": rows, "B": rows})
    assert len(z) == 120 and z["B.joint.rate"][0].sum() == 87


def test_only_project_requested_heads_and_recreate_independent_output(monkeypatch):
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_subset_gpu as g

    fixed = p.selection(fake())

    class Attention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.out_proj = torch.nn.Identity()
            self.o_proj = self.out_proj

        def forward(self, x):
            return self.out_proj(x.cumsum(1))

    attn = Attention()
    monkeypatch.setattr(g.st, "forward", lambda layer, b, h: attn(h))
    h = torch.arange(2 * 26 * 2, dtype=torch.float32).view(2, 26, 2).repeat(32, 1, 2048)
    for i in range(15, 29):
        if i in p.scan.LAYERS:
            layer = SimpleNamespace(
                linear_attn=attn,
                self_attn=attn,
                layer_type="linear_attention" if i % 4 != 3 else "full_attention",
            )
            donors, m = g.layout(fixed, i, "cpu")
            assert (
                m[10].sum() == 14 and m[10, :, 0].sum() == 7 and m[10, :, 2].sum() == 0
            )
            assert m[22].any(-1).nonzero().flatten().tolist() == [1, 2, 4, 5, 7, 8, 10]
            assert torch.equal(m[10] | m[16], m[8]) and not (m[10] & m[16]).any()
            assert donors[22:26].tolist() == [1, 0, 2, 3]
            z = g.step(layer, {}, h, 8, i, {i: (donors, m)})
        else:
            z = h.cumsum(1)
        h = g.boundary(h + z / 32, 8, i)
    assert all(
        g.engine.pack(h)[p.I[x]].equal(g.engine.pack(h)[p.I[y]]) for x, y in p.REPLAYS
    )
    assert not g.engine.pack(h)[10].equal(g.engine.pack(h)[12])
