import numpy as np
import pytest

from experiments.cale import pivot_senna_rank as r


def test_holdout_controls_and_prefix_never_select_the_winner():
    n = r.N
    grid = np.zeros((24, 2, 3 * n + 2, 96))
    grid[:, :, -1] = 1
    grid[:, :, n : 2 * n] = 1
    grid[12:, :, :n] = 42
    grid[2:6, :, :n] = 99
    grid[:, :, 2 * n] = 17
    grid[:, :, 4:6] = 0.25
    grid[:, :, n + 4 : n + 6] = 0.75
    grid[:, :, 3] = 0.9
    grid[:, :, n + 3] = 0.1
    grid[7, 1, n + 3] = 1
    row = r.selection(grid)
    assert row["winner"] == r.p.WRITES[4]
    assert row["ranking"][:2] == [[r.p.WRITES[k], 0.25] for k in (4, 5)]
    grid[0, 0, -1] = 0
    with pytest.raises(ValueError, match="zero parent"):
        r.selection(grid)
    with pytest.raises(ValueError, match="grid"):
        r.selection(grid[:-1])


def test_alignment_is_energy_weighted_and_does_not_clip_negatives():
    t = np.zeros((3 * r.N + 2, 96))
    t[-1, :2] = [1, -2]
    t[0, :2] = [1, 2]
    t[r.N, :2] = [0, 1]
    t[-3] = t[-1]
    v = r.ratios(t)
    assert v[0, 0] == -3 / 5 and v[1, 0] == 1.4 and v[2, -1] == 1
