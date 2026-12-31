"""Check projection, pack integrity and orientation without the real checkpoint."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from experiments.cale import pivot_tributary_gpu as gpu

b = gpu.bridge


def test_runtime_attention_type_and_exact_source(monkeypatch):
    w = torch.zeros(2048, 4096, dtype=torch.bfloat16)
    monkeypatch.setattr(gpu.pre.port.pack_model, "tensor", lambda *_: w)
    op = SimpleNamespace(weight=w.clone(), bias=None)
    layer = SimpleNamespace(
        layer_type="indexed_attention", ple=None, self_attn=SimpleNamespace(o_proj=op)
    )
    assert gpu.pre.projection(layer, None, None) == gpu.pre.digest(w)
    op.weight[0, 0] = 1
    with pytest.raises(ValueError, match="35 projection"):
        gpu.pre.projection(layer, None, None)
    for name in ("linear_attention", "full_attention"):
        layer.layer_type = name
        with pytest.raises(ValueError, match="35 runtime type"):
            gpu.pre.projection(layer, None, None)


def test_column_round_trip_and_local_mask(tmp_path):
    w = torch.ones(2048, 4096, dtype=torch.bfloat16)
    order = list(reversed(range(16)))
    path = tmp_path / "p.safetensors"
    ops, sums = b.pack(w, order, path)
    assert len(sums) == 8
    for k, suffix, ids in b.groups(order):
        ix, mask, restored = ops[str(k) + suffix]
        assert len(ix) == k * 256 and ix[0] == ids[0] * 256
        assert restored.equal(w) and mask.count_nonzero() == 2048 * (4096 - 256 * k)
        x = torch.zeros(2, 4096, dtype=w.dtype)
        z = b.exchange(x, x + 1, ix)
        assert z.count_nonzero() == 2 * 256 * k and not (z @ mask.T).any()
    assert w.min() == 1
    with pytest.raises(ValueError, match="column pack"):
        b.pack(w, list(range(16)), path)
    with pytest.raises(ValueError, match="head indices"):
        b.columns([3, 3])


def test_before_projection_batch_width_and_additive_conservation():
    x = torch.ones(64, 4096)
    y = x.clone()
    y[:, 0] = 3
    w = torch.zeros(4, 4096)
    w[:, 0] = 2
    a, c = b.project(w, x, y)
    assert (a == 2).all() and (c == 6).all()
    mat = torch.ones(2048, 4096, dtype=torch.bfloat16)
    attribution = gpu.pre.attribution(mat, x, y)
    for row in attribution:
        assert row[0] == row[-1] == 32 * 2048 * 4 and not any(row[1:-1])


def test_within_then_between_control_labels():
    x = torch.zeros(64, 8192, dtype=torch.bfloat16)
    y = x.clone()
    y[:, 0] = 1
    rot, grams = b.controls(x, y)
    assert (rot[0, :, 1024] == -1).all()
    assert (rot[2, :, 4096] == -1).all()
    assert rot[::2].equal(-rot[1::2])
    for m in grams:
        assert m[0] == [32, 0, 0, 0, 0]
        assert [m[i][i] for i in range(5)] == [32] * 5
