"""Isolated impulse measurements must detect silent and misplaced channels."""

import pytest


def test_kernel_uses_position_61_with_lag_two_and_excludes_59():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_initials_filters as f

    w = torch.ones((8192, 1, 4), dtype=torch.bfloat16)
    w[:2048, 0, 1] = 0
    w[2048:2053, 0, 1] = 0
    w[4100:, 0, 1] = 0
    w[:, :, 3] = 3
    w[:, :, 0] = 2
    before = w.clone()
    assert f.check_weights(w) == [0, 2043, 4]
    assert w.equal(before)
    assert f.response(w[:32].float(), 60).tolist() == [2] * 32
    with pytest.raises(ValueError):
        f.response(w[:, :, 1:], 61)
