"""Use analytic K and V terms to distinguish additive reconstruction from cancellation."""

import numpy as np
import pytest

from experiments.cale import pivot_strait as p
from experiments.cale import pivot_strait_partition as audit


def known_grid():
    # K controls two positions jointly. V is a sum of two disjoint contributions.
    def score(q, g, k, v):
        u = p.SITES[k]
        w = p.SITES[v]
        return q * (1 - 2 * (23 in u and 55 in u)) * ((40 in w) + 2 * (43 in w))

    return np.array([np.full(96, score(*t), float) for t in p.CORNERS])


def test_value_partition_closes_while_nonlinear_key_partition_does_not():
    values = audit.report.measure(known_grid())
    d = audit.decompose(values)
    assert np.all(d["value.error"] == 0)
    assert np.all(d["key.error"] == 6)
    assert np.all(d["mapError"] == 0)
    weights = np.full((10, 192), 1 / 192)
    s = audit.describe([values] * 16, weights)
    assert s["key.relative"] == pytest.approx(1)
    assert s["value.relative"] == 0
    with pytest.raises(ValueError, match="conditions"):
        audit.describe([values] * 15, weights)


def test_absolute_errors_survive_cancellation_and_zero_effect_has_no_ratio():
    values = audit.report.measure(known_grid() * 0)
    values["value.put.cue"] = np.tile([1.0, -1.0], 48)
    values["map.cue.ends"] += 1
    values["map.rest.cue"] -= 1
    d = audit.describe([values] * 16, np.full((10, 192), 1 / 192))
    assert d["value.relative"] is None and d["key.relative"] is None
    assert d["value.error"][1] == 1 and d["value.signed"][1] == 0
    assert d["mapError"][1] == 2
