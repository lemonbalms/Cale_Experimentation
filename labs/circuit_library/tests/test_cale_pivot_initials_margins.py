"""Protect the sign and conditioning of the descriptive margin check."""

import numpy as np
import pytest

from experiments.cale import pivot_initials_margins as g


def test_compares_to_opposite_target_with_same_index():
    p = g.v.p
    a = np.zeros((2, len(p.ARMS), 7, 13))
    a[1, :, :, 0] = np.arange(1, 8)
    a[1, :, :, 9] = 1
    a[1, :, :, 10] = 3
    a[1, :, :, 1] = 2
    a[:, p.ARMS.index("late")] = a[::-1, 0]
    a[0, p.ARMS.index("markers")] = 0.5 * a[1, 0]
    r = g.summarize(a, p.ARMS)
    assert [r[k]["delta"] for k in ("U", "C", "near")] == [3, 1, 2]
    for k in g.RIVALS:
        assert r[k]["routes"]["late"] == [1, 1]
        assert r[k]["routes"]["~late"] == [0, 0]
        assert r[k]["routes"]["markers"] == [0.75, 0]
        assert r[k]["routes"]["~markers"] == [1, 0.75]
    with pytest.raises(ValueError, match="movement"):
        g.summarize(np.zeros_like(a), p.ARMS)
