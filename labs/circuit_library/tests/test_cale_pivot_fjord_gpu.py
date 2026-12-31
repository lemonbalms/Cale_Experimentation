"""Check head layout, exact row deletion, donor mixing and missing controls on CPU."""

import pytest

torch = pytest.importorskip("torch")

from experiments.cale import pivot_fjord_gpu as gpu

bridge = gpu.bridge
a = bridge.attention


def test_head_rows_are_interleaved_and_reloaded(tmp_path):
    w = (torch.arange(8192 * 3).reshape(8192, 3) % 13).float()
    x = torch.arange(24).view(2, 4, 3).float()
    baseline = x @ w.T
    path = tmp_path / "rows.safetensors"
    saved, hashes = a.pack(w, path)
    assert set(hashes) == {"6Q", "6G", "7Q", "7G"}
    assert a.indices(7, "G")[0] == 7 * 512 + 256
    rows = a.query_rows(w, x, baseline, saved)
    for key, out in rows.items():
        ix = a.indices(int(key[0]), key[1])
        assert out.equal(baseline[:, -1].index_fill(1, ix, 0))
        assert torch.sigmoid(out[:, ix]).eq(0.5).all()
    saved["7Q"][0, 0] += 1
    with pytest.raises(ValueError, match="query restoration"):
        a.query_rows(w, x, baseline, saved)


def test_sixteen_corners_and_undo_on_an_attention_fixture(monkeypatch):
    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Identity()
            self.k_proj = torch.nn.Identity()
            self.v_proj = torch.nn.Identity()
            self.o_proj = torch.nn.Identity()

        def forward(self, x):
            q, g = self.q_proj(x).unflatten(-1, (16, 2, 256)).unbind(-2)
            k = self.k_proj(x[:, :, :256])
            v = self.v_proj(x[:, :, :256])
            z = q + 2 * g + 4 * k.unsqueeze(2) + 8 * v.unsqueeze(2)
            return self.o_proj(z.flatten(2))

    monkeypatch.setattr(a.base.prev, "last", lambda x: x[:, -1])
    op = Toy()

    def source(c):
        x = torch.full((2, 3, 8192), float(c))
        return {
            "q": x[:, -1],
            "k": x[:, :, :256],
            "v": x[:, :, :256],
            "args": (x,),
            "kwargs": {},
        }

    lhs, rhs = source(0), source(1)
    for mask in range(16):
        assert a.replay(op, lhs, rhs, mask).eq(mask).all()
        assert a.replay(op, rhs, lhs, mask).eq(15 - mask).all()
    assert op(*lhs["args"]).eq(0).all()
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in op.modules())


def test_shifts_match_sibling_norm_but_flag_missing_directions():
    x = torch.zeros(4, 8192, dtype=torch.bfloat16)
    y = x.clone()
    y[:, 0] = 2
    sibling = 9 * y.double().roll(1, 1)
    sibling[2].zero_()
    pts, geo = bridge.controls(x, y, sibling)
    assert (pts[:4:2] == -pts[1:4:2]).all()
    assert pts[4, :, 1].tolist() == [2, 2, 0, 2]
    assert [row["missing"] for row in geo] == [1, 0]
    rows = [{"geometry": dict.fromkeys(gpu.p.ACTIONS, geo)}] * 3
    assert not gpu.verify.geometry(rows, 0)["putQ"]["peer"]
    assert gpu.verify.geometry(rows, 1)["putQ"]["peer"]
