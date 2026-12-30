"""Failure cases for vocabulary compression, paired inference and interacting writes."""

import itertools
from math import comb

import numpy as np
import pytest

from experiments.cale import pivot_alder_data as d
from experiments.cale import pivot_alder_factor as f


def test_signed_tail_ties_and_block_gate():
    family = f.Family()
    for n in (96, 960):
        x = np.zeros((4, n // 4))
        x[:, :5] = 1
        assert family.both(str(n), x.ravel(), 0)
        assert family.tests[str(n) + ".more"]["p"] == 2**-20
        x[-1, :] = 0
        x[0, :10] = 1
        assert not family.test("empty" + str(n), x.ravel())
        assert not family.test("ties" + str(n), np.zeros(n))
        for yes in (0, 1, n // 2, n - 2, n):
            assert (
                f.tail(yes, n - yes)
                == sum(comb(n, k) for k in range(yes, n + 1)) / 2**n
            )
    with pytest.raises(ValueError, match="test inventory"):
        family.test("bad", np.ones(3840))


def test_factorial_matches_all_orders_for_joint_effect():
    grid = np.random.default_rng(3).integers(-20, 20, (96, 2, 32, 3)).astype(float)
    a = f.shapley(grid)
    assert np.array_equal(sum(a.values()), 120 * (grid[:, :, 31] - grid[:, :, 0]))
    for j, v in enumerate(a.values()):
        expected = 0
        for order in itertools.permutations(range(5)):
            before = sum(1 << k for k in order[: order.index(j)])
            expected += grid[:, :, before + (1 << j)] - grid[:, :, before]
        assert np.array_equal(v, expected)
    grid[:] = 0
    grid[:, :, 3::4] = 2
    x = f.shapley(grid)
    assert (
        (x["carry"] == 120).all() and (x["shared"] == 120).all() and not x["mlp"].any()
    )


def test_non_c_bounds_order_and_compressed_ties():
    rows = np.tile([3, 2, 4, 0, 1, 32, 33, 3, 2, 3, 5, -1], (1, 64, 1))
    d.compact(rows, 1)
    scores = f.summary(
        {"truth": np.tile([32, 34], (32, 1))}, rows.reshape(32, 2, 1, 12)
    )
    assert scores["original"]["wins"] == [[0], [32]]
    assert scores["protected"]["ties"] == [[32], [32]]
    assert scores["minus"]["wins"] == [[32], [0]]
    changed = rows.copy()
    changed[0, 1, 5] = 34
    with pytest.raises(ValueError, match="non-C top"):
        d.compact(changed, 1)
    changed = rows.copy()
    changed[0, 1, 1] = 6
    with pytest.raises(ValueError, match="non-C letter"):
        d.compact(changed, 1)
    bank = {"original": np.tile([3, 2, 4, 0, 1, 34, 32, 4, 3], (64, 1))}
    d.verify_endpoint(rows[0], bank)
    bank["original"][0, 5] = 35
    with pytest.raises(ValueError, match="winner endpoint"):
        d.verify_endpoint(rows[0], bank)
