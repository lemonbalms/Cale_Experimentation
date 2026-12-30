"""Verify that the calibration data cannot include new backgrounds or first queries."""

import json

import pytest

from experiments.cale import pivot_birch as p


def test_calibration_uses_only_prior_ac_endings():
    assert p.spec() == json.loads((p.ROOT / "pivot-birch-inputs.json").read_bytes())
    assert p.spec()["pairs"] == p.old.spec()["pairs"]
    assert p.old.selection()[1]["T1"] == [p.TARGET]
    assert list(p.SCAN) == [
        i
        for i in range(24)
        if p.GROUPS[i // 8] == "AC" and p.FRAMES[i % 8][-1] == "last"
    ]


def test_capture_uses_final_token_and_rejects_changed_channel():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from experiments.cale import pivot_birch_gpu as worker

    x = torch.arange(64 * 64 * 3).view(64, 64, 3)
    assert worker.last(x.flatten(0, 1)).equal(x[:, -1])
    h = SimpleNamespace(
        gate_proj=lambda v: v, up_proj=lambda v: -v, act_fn=lambda x: x.relu()
    )
    z = torch.arange(64 * 512).reshape(64, 512)
    s = {"act": z, "up": -z, "mid": -z * z}
    assert worker.read(h, z, s)["channel"][0] == [404, -404, 404, -(404**2)]
    s["up"][2, 404] = 0
    with pytest.raises(ValueError, match="input replay"):
        worker.read(h, z, s)
