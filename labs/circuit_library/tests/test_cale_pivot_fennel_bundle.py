"""The two-column artifact has to restore the exact host projection."""

import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_fennel_bundle as b


def test_disk_slice_rejects_another_identity_and_restores_two_columns(tmp_path):
    f = tmp_path / "slice.safetensors"
    x = torch.randn((2048, 512), dtype=torch.bfloat16)
    src = x.clone()
    meta = b.snapshot(f, x, "frozen")
    x[:, b.IDS] = 0
    with pytest.raises(ValueError, match="identity"):
        b.reload(f, x, {**meta, "rank": "other"})
    b.reload(f, x, meta)
    assert x.equal(src)
    assert f.stat().st_size < 10000
    x[:, b.IDS] = 0
    x[0, 0] = 9
    with pytest.raises(ValueError, match="restored projection"):
        b.reload(f, x, meta)
