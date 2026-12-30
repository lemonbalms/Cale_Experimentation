"""Ensure that the extra output component is orthogonal to the first prediction."""

import numpy as np
import pytest

from experiments.cale import pivot_walnut_overlap as o


def test_remove_shared_direction_before_measuring_new_coefficient():
    u = np.array([1.0, 0.0, 0.0])
    v = np.array([0.6, 0.8, 0.0])
    observed = o.decompose([u, u, u * 4, v], 2.0, 3.6)
    assert observed["cosine"] == pytest.approx(0.6)
    assert observed["along_first"] == pytest.approx(1.2)
    assert observed["orthogonal_coefficient"] == pytest.approx(3.0)
    with pytest.raises(Exception, match="noncollinear"):
        o.decompose([u, u, u, u], 2.0, 3.6)


def test_energy_keeps_realized_rounding_and_excludes_rotations():
    items = {k: np.zeros((2, 4, 3, 3)) for k in o.KEYS}
    for key, value in zip(o.KEYS, [2, 3, 5, 1, 4.25], strict=True):
        items[key][:, :, 0, 0] = value
        items[key][:, :, 1, 1] = 99
    r = o.sizes([items, items])
    assert r["P_over_PR"] == pytest.approx(0.4)
    assert r["S_over_T"] == pytest.approx(0.2)
    assert r["rounding_residual"] == pytest.approx(0.05)
