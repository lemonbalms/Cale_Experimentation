"""Changing a score, a win and the count of affected lists are distinct events."""

import numpy as np
import pytest

from experiments.cale import pivot_fir_agreement as a


def test_repeated_failures_count_as_one_stem_and_margin_is_stricter():
    clean = np.ones((4, 3))
    live = clean.copy()
    live[:3, 1] = 0
    restored = clean * 2
    restored[0, 0] = 0
    data = a.describe(clean, live, restored)
    assert data["affected_stems"] == 1
    assert data["induced"] == data["recovered"] == [1, 1, 1, 0]
    assert data["new_losses"] == [1, 0, 0, 0]
    assert data["strict_matches"] == 11 and data["exact_margins"] == 0
    with pytest.raises(ValueError):
        a.describe(clean[:3], live, restored)
