"""Negative checks for malformed inputs and non-comparable edit sizes."""

import json

import numpy as np
import pytest

from experiments.cale import pivot_flint as p
from experiments.cale import pivot_flint_data as d


def test_calibration_tampering_and_mismatched_controls_are_detected():
    job = json.loads((p.ROOT / "pivot-427/flint-0.json").read_bytes())
    row = job["rows"][0]
    d.validate(row, 0)
    a = row["reader"]["clean"]["other"]["top"][0]
    a[0] = p.IDS[0]
    with pytest.raises(ValueError, match="unchanged candidates"):
        d.validate(row, 0)
    stats = row["geometry"]
    original = stats["mean.1"]
    original["leak"][0][0] = 0.051
    assert not d.geometry(stats)["mean.1"]["valid"]
    original["lengths"][0][2] += 0.03
    with pytest.raises(ValueError, match="row norms"):
        d.geometry(stats)


def test_geometry_rejects_collinear_but_length_matched_controls():
    stats = {}
    for key in p.MODES:
        radius = int(key[-1]) * p.fit.RADIUS
        pair = np.eye(3) * 2 * radius**2
        stats[key] = {
            "lengths": np.full((3, 6), radius).tolist(),
            "leak": np.zeros((3, 6)).tolist(),
            "gram": np.stack([pair] * 3).tolist(),
            "digests": [c * 64 for c in "123"],
        }
    assert all(val["valid"] for val in d.geometry(stats).values())
    a = stats["tight.1"]["gram"][1]
    a[0][1] = a[1][0] = a[0][0]
    assert not d.geometry(stats)["tight.1"]["valid"]
