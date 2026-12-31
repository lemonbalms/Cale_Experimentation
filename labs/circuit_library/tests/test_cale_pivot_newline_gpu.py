"""Sentinel arrays for both directions, complements and simultaneous edits."""

import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_newline_gpu as gpu


def test_full_pair_not_sum_or_adjacent_substitute(monkeypatch):
    x = torch.zeros((4, 64, 512), dtype=torch.bfloat16)
    y = torch.ones_like(x)
    assert gpu.verify_pairs(x, y) == 12
    monkeypatch.setitem(gpu.p.SITES, "no_late", gpu.p.SITES["no_markers"])
    with pytest.raises(ValueError, match="pair identity"):
        gpu.verify_pairs(x, y)


def test_late_splice_matches_both_singletons_in_either_order():
    x = torch.zeros((2, 64, 512), dtype=torch.bfloat16)
    y = torch.randn_like(x)

    def transfer(a, key):
        return gpu.core.splice(a, y, key, gpu.p)

    for i, j in (("user", "assistant"), ("assistant", "user")):
        together = transfer(x, "late")
        assert transfer(transfer(x, i), j).equal(together)
        assert not transfer(x, i).equal(together)
