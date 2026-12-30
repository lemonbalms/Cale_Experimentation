"""Use a direct block convolution to check the diagnostic sampling bound."""

import numpy as np
import pytest

from experiments.cale import pivot_fir_capacity as c


def test_diagnostic_counts_use_only_disjoint_new_stems():
    rows = list(c.candidates())
    assert len(rows) == 979
    assert len({frozenset(a[1:5]) for a, b in rows}) == 979
    assert all(len(set(a[1:4]) & set("BD")) == 1 for a, b in rows)
    assert len({frozenset(w) for pair in rows for w in pair}) == 1958


@pytest.mark.parametrize("rate", [0.0, 0.04, 0.06, 0.08, 1.0])
def test_one_wording_ceiling_needs_enough_wins_in_total_and_every_block(rate):
    assert c.minimum(c.p.FAMILY) == 23
    assert c.minimum(256) == 14
    v = np.array([1.0])
    for _ in range(24):
        v = np.convolve(v, [1 - rate, rate])
    v[0] = 0
    half = np.convolve(v, v)
    expected = np.convolve(half, half)[23:].sum()
    assert c.opportunity(96, rate) == pytest.approx(expected, abs=1e-14)
    with pytest.raises(ValueError):
        c.opportunity(95, rate)
