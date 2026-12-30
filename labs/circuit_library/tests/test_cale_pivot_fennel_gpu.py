"""Selection uses only sealed replay inputs and a single changed channel at a time."""

import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_fennel_gpu as g


def test_swap_keeps_other_columns_and_both_endpoints():
    src = torch.arange(32).reshape(4, 8)
    dst = src.neg()
    v = g.switch(src, dst, [1, 6])
    assert v[:, [1, 6]].equal(dst[:, [1, 6]])
    assert v[:, [0, 2, 3, 4, 5, 7]].equal(src[:, [0, 2, 3, 4, 5, 7]])
    assert src.sum() == 496 and dst.sum() == -496


def test_first_two_frames_are_discovery_last_only(monkeypatch):
    a = list(range(384))
    b = list(range(1000, 1384))
    monkeypatch.setattr(g.p.old, "pairs", lambda: a)
    monkeypatch.setattr(g.p, "pairs", lambda: b)

    def encode(tok, job, rows, groups):
        assert rows == a[192:288] + b and job == 1 and groups == 5
        return list(range(40))

    monkeypatch.setattr(g.g.base, "encode", encode)
    assert g.encode(None, 1) == [
        1,
        7,
        8,
        9,
        14,
        15,
        16,
        17,
        22,
        23,
        24,
        25,
        30,
        31,
        32,
        33,
        38,
        39,
    ]
