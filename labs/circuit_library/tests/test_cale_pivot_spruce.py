"""Screen only the archived AC sample, with one true channel removed per row."""

import json

import pytest

from experiments.cale import pivot_spruce as p


def test_only_archived_ac_ends_enter_calibration():
    assert p.spec() == json.loads((p.ROOT / "pivot-spruce-inputs.json").read_bytes())
    assert p.spec()["pairs"] == p.old.spec()["pairs"]
    assert [
        i
        for i in range(24)
        if p.GROUPS[i // 8] == "AC" and p.FRAMES[i % 8][2] == "last"
    ] == list(p.SCAN)


def test_every_row_restores_exactly_one_distinct_column():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_spruce_gpu as worker

    x = torch.arange(64 * 512).reshape(64, 512)
    for k in range(0, 512, 64):
        rows = worker.single_grid(x, -x - 1, k)
        assert torch.all((rows == x).sum(2) == 1)
        assert (
            (rows == x)
            .long()
            .argmax(2)
            .equal(torch.arange(k, k + 64)[:, None].expand(64, 64))
        )
        assert ((rows == -x - 1) | (rows == x)).all()


def test_vectorized_write_agrees_with_independent_injections():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_spruce_gpu as worker

    b = {
        "res": torch.randn(3, 32),
        "gate": torch.randn(3, 1),
        "gain": torch.randn(3, 4),
        "routed": torch.randn(3, 8),
    }
    z = torch.randn(9, 3, 8)
    assert worker.inject(b, z).equal(torch.stack([worker.inject(b, v) for v in z]))
