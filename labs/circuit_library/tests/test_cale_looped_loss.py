import math
import os
from pathlib import Path

import numpy as np
import pytest

from experiments.cale import looped_loss as loss


def test_cross_entropy_keeps_small_losses_and_scores_incorrect_choices():
    labels = np.array([1, 0, 1, 0])
    scores = np.array([[2, 2], [40, 0], [0, 40], [1, 3]], dtype=np.float32)
    tiny = math.log1p(math.exp(-40))
    actual = loss.cross_entropy(scores, labels)
    expected = [math.log(2), tiny, tiny, math.log1p(math.exp(2))]
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0)
    np.testing.assert_allclose(loss.cross_entropy(scores + 7, labels), actual)


def test_output_scale_changes_loss_without_changing_the_maze_solution():
    if "LOOPED_MAZE_DIR" not in os.environ:
        pytest.skip("set LOOPED_MAZE_DIR to replay the public weights")
    root = Path(os.environ["LOOPED_MAZE_DIR"])
    q, y = loss.full.records(root)
    d = loss.full.d
    w = d.m.read(root / "maze.npz")
    h, fixed = d.final_state(w, q[:2], 30)
    assert all(fixed)
    targets = np.array([[d.CHARS.index(c) for c in row] for row in y[:2]])
    scores = h @ w["out.W"] + w["out.b"]
    np.testing.assert_array_equal(scores.argmax(-1), targets)
    np.testing.assert_array_equal((20 * scores).argmax(-1), targets)
    assert 0.8 < loss.cross_entropy(scores, targets).mean() < 0.9
    assert 0 < loss.cross_entropy(20 * scores, targets).mean() < 1e-8
