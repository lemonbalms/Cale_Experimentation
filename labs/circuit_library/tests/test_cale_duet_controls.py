"""Check directional replacements at both layer inputs in native precision."""

import pytest

torch = pytest.importorskip("torch")
from experiments.cale import duet_paths as m


def test_projection_and_rotations_only_replace_receiver_u():
    g = torch.Generator().manual_seed(51)
    x = torch.randn(1, 94, 128, generator=g).to(torch.bfloat16)
    y = x.clone()
    w = x.clone()
    for z in (y, w):
        z[:, 55] = torch.randn(128, generator=g)
    log = {}
    sources = m.controls_at(27, x, y, w, log)
    assert set(sources) == set("wabWAB")
    for key, z in sources.items():
        base = y if key.isupper() else x
        assert torch.equal(m.op.splice(base, z), z)
        assert not torch.equal(z, base)
    for row in log.values():
        assert abs(row["wrong"][0] - 1) < 0.02 and row["error"] < 1e-9
    with pytest.raises(ValueError, match="zero length"):
        m.rescale(x, y, x)
