"""CPU fixtures for the measured GPU replay and shared KV checks."""

import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_littoral_gpu as gpu

p = gpu.p


def test_prefix_equality_is_bitwise_and_counts_are_for_selected_kv_group():
    x = torch.zeros((6, 64, 512), dtype=torch.bfloat16)
    y = x.clone()
    y[1, 63, 15] = 1
    y[3, 63, 500] = 7
    y[4, 23, 1] = 8
    changed = gpu.differences(x, y, 256)
    assert changed[1][63] == 1 and changed[0][23] == 1 and sum(map(sum, changed)) == 2
    assert gpu.splice_checks(x, y) == 4
    y[1, 0, 300] = -0.0
    with pytest.raises(ValueError, match="early change"):
        gpu.differences(x, y, 256)
    with pytest.raises(ValueError, match="must agree"):
        gpu.splice_checks(x, y)


def test_shared_group_detects_leakage_from_second_block(monkeypatch):
    def source(n):
        return {
            "q": None,
            "k": torch.full((2, 64, 512), n, dtype=torch.bfloat16),
            "v": torch.full((2, 64, 512), 2 * n, dtype=torch.bfloat16),
        }

    leaking = False

    def read(att, s, d, mask):
        x = (d if mask & 4 else s)["k"] + (d if mask & 8 else s)["v"]
        return x[:, -1, 256 if leaking else 0, None].expand(-1, 4096)

    monkeypatch.setattr(gpu.prior.attn, "replay", read)
    assert gpu.verify_group(None, source(0), source(1)) == 6
    leaking = True
    with pytest.raises(ValueError, match="KV mismatch"):
        gpu.verify_group(None, source(0), source(1))


def test_readout_follows_this_study_and_partition(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(p, "words", lambda i: [("ABCDEZ", "ZBCDEA")] * 96)
    monkeypatch.setattr(p, "rival", lambda i: [("Z", "A")] * 96)
    monkeypatch.setattr(p.last, "words", lambda i: [])
    x = torch.zeros((64, 64), dtype=torch.long)
    x[:, 40:56:3] = torch.tensor(
        [[ord(c) - 33 for c in w] for w in ("ABCDEZ", "ZBCDEA")] * 32
    )
    head = SimpleNamespace(weight=torch.arange(100).reshape(100, 1))
    t = {"b": [{"x": x}], "n": 0}
    assert gpu.prior.readout_axis(t, 2, head, p).flatten().tolist() == [-25, 25] * 32
    for site in p.REGIONS:
        a = gpu.prior.splice(x, x + 1, site, p)
        b = gpu.prior.splice(x + 1, x, "no_" + site, p)
        assert a.equal(b) and (a != x).sum() == len(p.SITES[site]) * 64
