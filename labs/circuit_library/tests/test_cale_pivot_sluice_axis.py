"""The change of sign only uses the original prompt's wording."""

import numpy as np
import pytest

from experiments.cale import pivot_sluice_axis as a


def test_orientation_preserves_rows_and_independent_blocks():
    jobs = []
    for j in range(3):
        rows = []
        for i in range(32):
            c, b, w = i // 16, (i // 8) % 2, (i // 2) % 2
            x = np.zeros((64, 256))
            x[:, 2 * b + c] = (-1) ** w * (j + 1)
            rows.append({"signal": {"delta": x}})
        jobs.append({"rows": rows})
    z = a.orient(jobs)
    for b, c in np.ndindex(2, 2):
        x = z[b, c]
        assert np.count_nonzero(x) == len(x) == 1536
        assert np.array_equal(x[:, 2 * b + c], np.repeat([1, 2, 3], 512))
    assert jobs[0]["rows"][2]["signal"]["delta"][0, 0] == -1


def test_opposite_block_fit_has_no_amplitude_leakage():
    z = np.zeros((2, 2, 8, 256))
    z[0, :, :, 0] = 1
    z[1, :, :, 0] = 2
    row = a.compare(z)
    assert row["meanCosine"] == 1
    for b, expected in enumerate((0.0, 0.75)):
        for r in row["heldOut"][b]:
            assert r["constant"] == expected
            assert r["aligned"] == r["n"] == 8
            assert r["projection"] == 1
            assert r["opposite"] < r["rotated"] < expected
    z[1] *= -1
    r = a.compare(z)["heldOut"][1][0]
    assert r["opposite"] == 0.75 and r["aligned"] == 0
    assert r["constant"] < 0 and r["projection"] == 1


def test_cancelled_training_mean_is_rejected():
    z = np.ones((2, 2, 2, 64))
    z[0, 0] *= -1
    with pytest.raises(ValueError, match="zero training"):
        a.compare(z)


def test_full_axis_if_local_raw_runs_exist():
    root = a.verify.p.ROOT
    if not (root / "pivot-sluice.json").is_file():
        pytest.skip("requires local raw runs")
    out = a.run(root)
    assert -1.0000001 <= out["meanCosine"] <= 1.0000001
    for pair in out["heldOut"]:
        for r in pair:
            assert r["n"] == 1536
            assert r["constant"] <= r["projection"] + 1e-10 <= 1.0000001
