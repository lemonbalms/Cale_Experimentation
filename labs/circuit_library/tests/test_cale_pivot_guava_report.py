"""Independent branch arithmetic and failures that must block a report."""

import numpy as np
import pytest

from experiments.cale import pivot_guava_report as r


def test_one_hot_scales_isolate_equal_and_opposite_components():
    # Change the first scale by 3, the second by -2, and add a joint effect 7.
    z = [
        (3 * bool(k & 1) - 2 * bool(k & 2) + 7 * ((k & 3) == 3)) + 10
        for k in r.p.STATES[:10]
    ]
    grid = np.array([*z, 16, 12, 25, 1])
    y = dict(zip(r.p.EFFECTS, r.contrasts(grid), strict=True))
    assert (y["solo0"], y["solo1"], y["solo0_vs_1"]) == (3, -2, 5)
    assert (y["omit0"], y["omit1"], y["omit2"], y["rest1"]) == (10, 5, 0, 3)
    assert (y["direct"], y["energy"], y["dot"], y["dot_vs_energy"]) == (8, 2, 6, 4)
    assert (y["frozen"], y["live"], y["update"]) == (9, 24, 15)


def test_reject_inconsistent_norms_or_invented_projection_diagnostics():
    item = {k: np.zeros((64, 14)) for k in r.data.VIEWS}
    item.update(
        values=np.zeros((64, 2)),
        forecast=np.zeros((64, 3, 3)),
        gram=np.zeros((64, 3, 3)),
        misses=np.zeros((64, 4)),
        norms=np.zeros((64, 4, 10)),
    )
    item["norms"][:, :, [0, 3, 4]] = 1
    assert not r.data.check_grid(item).any()
    for k, ix in (
        ("norms", (0, 0, 7)),
        ("norms", (0, 3, 4)),
        ("norms", (0, 0, 2)),
        ("misses", (1, 0)),
        ("forecast", (2, 2, 2)),
        ("plus", (2, 13)),
        ("rows", (0, 3)),
    ):
        before = item[k][ix]
        item[k][ix] += 1
        with pytest.raises(ValueError):
            r.data.check_grid(item)
        item[k][ix] = before


def test_geometry_does_not_inherit_eligibility_of_unused_cell():
    a = [{**dict.fromkeys(r.FIELDS, j), "ok": j != 2} for j in (3, 2, 1, 0)]
    v = [r.combine(a, w) for w in r.p.CUES.values()]
    assert [u["ok"] for u in v] == [True, True, False, False, True, False]


def test_unchanged_scores_cannot_be_certified_from_signs_alone():
    x = np.zeros(384)
    z = r.accuracy(x, x)
    assert z["relative"] is None and z["sign"] == 1 and not z["pass"]
