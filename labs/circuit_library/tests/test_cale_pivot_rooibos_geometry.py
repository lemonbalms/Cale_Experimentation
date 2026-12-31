import numpy as np
import pytest

from experiments.cale import pivot_rooibos_geometry as g


def test_complement_at_a38_has_a_changed_origin():
    x = {"d7": [4, -7], "p7": [1, -3], "d0": [2, -4]}
    y = {"d7": [-4, 7], "p7": [-2, 3], "d0": [-3, 4]}
    assert g.closure(x, y) == 0
    y["d0"][0] = 3
    assert g.closure(x, y) == 6


def test_alignment_and_energy_are_distinct():
    raw = {k: np.array([[2.0, 1.0], [1.0, 1.0]]) for k in g.KEYS}
    e = {k: [28, 7, 0, 8, 1] for k in g.KEYS}
    raw["u31"] *= -1
    m = g.describe(raw, e, "change")["sources"]["u31"]
    assert m["placement_order"] == {"greater": 0, "equal": 1, "less": 1}
    assert m["projected_fraction"] == 0.25 and m["signed_alignment"] == -1
    assert m["off_axis_after_rounding"] == 0.125
    with pytest.raises(ValueError):
        g.describe(raw, {**e, "u31": [28, 6, 0, 8, 1]}, "change")
