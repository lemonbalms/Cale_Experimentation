"""Keep post-hoc subgroup comparisons disjoint and clustered by stem."""

import json

import numpy as np
import pytest

from experiments.cale import pivot_diction as p
from experiments.cale import pivot_diction_runners as a


def test_joint_wins_require_same_unique_second_not_merely_same_score():
    y = np.tile([4, 3, 32, 33, 4, 3, 0, 0], (2, 6, 1))
    y[1, 1:3, 3] = 34
    y[1, 4, 0] = 3
    y[0, 5, 5] = 4
    ties = np.zeros((2, 6), bool)
    ties[0, 2] = ties[1, 3] = True
    masks, rival = a.partition(y, ties, np.full(6, 33))
    assert np.array_equal(masks.sum(1), [1, 1, 2])
    assert masks[0, 0] and masks[1, 1] and masks[2, 2] and masks[2, 3]
    assert rival[0] and not rival[1]


def test_weights_are_applied_to_sums_and_paired_denominators_together():
    x = np.zeros((192, len(a.COLS)))
    x[:2, 0] = [3, 1]
    x[:2, 2] = [3, 5]
    w = np.zeros((3, 192))
    w[0, 0] = 1
    w[1, 1] = 1
    w[2, 2] = 1
    t = a.estimate(x, w)
    assert t["draws"] == t["stems"] == 2
    assert t["pairs"] == 4
    assert np.allclose(t["ci"]["end.list"], [1.1, 2, 4.9])


def test_raw_token_decomposition_removes_common_score_changes():
    scores = np.random.default_rng(701).integers(-32, 32, (4, 2, len(p.NAMES), 96)) / 8
    d = a.decompose(*scores[:3])
    shifted = a.decompose(*(scores[:3] + scores[3]))
    assert all(np.array_equal(d[k], shifted[k]) for k in (0, 1, 5))
    assert np.array_equal(d[0] - d[1], d[5])
    assert not np.array_equal(shifted[2], d[2])


def test_individual_runner_tables_recompute_from_scores():
    path = p.ROOT / "pivot-diction-runners.json"
    if not path.exists():
        pytest.skip("requires private runner scores")
    assert json.loads(path.read_bytes()) == a.r.core.old.stable(a.run())
