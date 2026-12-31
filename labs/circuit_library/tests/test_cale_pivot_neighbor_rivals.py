"""Check fixed alternatives even when the original winner is neither endpoint."""

import numpy as np
import pytest

from experiments.cale import pivot_neighbor as p
from experiments.cale import pivot_neighbor_rivals as rivals


def fixture():
    scores = np.zeros((len(p.PATHS), 1, 1, 2, 1, 2, 9))
    extra = np.zeros((*scores.shape[:-1], 8))
    ids = np.zeros(scores.shape[1:-1] + (8,), int)
    for q in (0, 1):
        for w in (0, 1):
            row = (
                [4, 2, 0, 32, 33, 4, 2, 0, 1]
                if w == 0
                else [1, 0, -2, 34, 32, 4, 1, 1, 1]
            )
            vals = [4, 2, 1, -1, -2, 0] if w == 0 else [1, 0, 4, -3, -4, -2]
            if q:
                row[3] = 37 if w == 0 else 35
                row[4] = 36 if w == 0 else 37
                vals.reverse()
            scores[:, 0, 0, q, 0, w] = row
            opp = [33, 34] if not q else [36, 35]
            ids[0, 0, q, 0, w] = [*range(32, 38), *(opp[::-1] if w else opp)]
            extra[:, 0, 0, q, 0, w] = [
                *vals,
                *(vals[t - 32] for t in ids[0, 0, q, 0, w, 6:]),
            ]
    cases = [
        {
            "indices": [0, 0, q, 0],
            "letters": "ABCDEF",
            "arms": {"native": {"strict": [True, False], "unique": [True, True]}},
        }
        for q in (0, 1)
    ]
    return scores, extra, ids, cases


def test_fixed_opponent_follows_the_error_across_both_prompts():
    a, b, ids, cases = fixture()
    out = rivals.compare(a, b, ids, cases)
    assert [row["rival"] for row in out["cases"]] == [34, 35]
    assert all(row["gap"]["native"] == [3, -3] for row in out["cases"])
    assert out["descriptive"]["inward2"]["late"] == 0
    ids[0, 0, 0, 0, 1, 6] = 38
    with pytest.raises(ValueError, match="same rivals"):
        rivals.compare(a, b, ids, cases)


def test_transfer_normalizes_by_paired_energy_and_keeps_overshoot():
    assert rivals.movement(np.zeros((2, 1, 2))) == [None, None]
    x = np.array([[[0, 1]], [[1, 0]], [[2, -1]], [[3, -2]]])
    assert rivals.movement(x) == [0.0, 1.0, 0.0, -3.0]
