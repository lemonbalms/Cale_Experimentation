"""Term masks, inconsistent null doses and behavior checks."""

import numpy as np
import pytest

from experiments.cale import pivot_cocoa_diagnostics as diag
from experiments.cale import pivot_cocoa_report as r


def test_equal_success_totals_can_hide_different_tokens():
    tokens = {k: np.zeros(1536) for k in ("source", "live", "live_no_dot3")}
    tokens["live"][0] = tokens["live_no_dot3"][1] = 1
    assert diag.divergence(tokens) == {"changed_from_source": 1, "live_no_dot3": 2}


def test_error_concentration_retains_the_full_denominator():
    z = np.zeros(384)
    predicted = z.copy()
    predicted[[5, 7]] = [3, 4]
    result = diag.concentration(z, predicted)
    assert result["worst_item_share"] == 16 / 25
    assert result["worst_four_share"] == 1.0
    assert result["rms"] == pytest.approx(5 / np.sqrt(384))
    with pytest.raises(ValueError, match="nonzero error"):
        diag.concentration(z, z)


def test_separate_dot_energy_and_joint_effect():
    x = []
    for d, e in r.p.GRID.values():
        x.append(
            70
            + 11 * bool(d & 8)
            + 3 * bool(e & 8)
            + 5 * bool(d & 1)
            + 7 * ((d & 9) == 9)
        )
    x += [71, 68, 84, 23]
    y = dict(zip(r.p.EFFECTS, r.contrasts(np.array(x)), strict=True))
    assert (y["solo0"], y["solo3"], y["solo03"]) == (5, 14, 26)
    assert (y["dot3"], y["drop_dot3"], y["energy3"], y["drop_energy3"]) == (
        11,
        18,
        3,
        3,
    )
    assert (y["pair_vs_3"], y["pair_vs_0"], y["joint"]) == (12, 21, 7)
    assert y["live_drop_dot3"] == 13 and y["live_drop_dot03"] == 16


def test_zero_step_and_stream_level_corruption():
    o = {k: np.zeros((64, 24)) for k in r.data.VIEWS}
    o.update(
        values=np.zeros((64, 2)),
        gram=np.zeros((64, 3, 3)),
        streams=np.zeros((64, 4, 3, 3)),
        misses=np.zeros((64, 12)),
        norms=np.zeros((64, 4, 11)),
        forecast=np.zeros((64, 6, 3)),
    )
    o["norms"][:, :, [0, 3, 4]] = 1
    assert not r.data.check_grid(o).any()
    for k, i in (
        ("streams", (3, 2, 0, 0)),
        ("plus", (0, 23)),
        ("rows", (0, 7)),
        ("misses", (0, 2)),
        ("norms", (0, 0, 5)),
        ("forecast", (3, 4, 2)),
    ):
        o[k][i] = 1
        with pytest.raises(ValueError):
            r.data.check_grid(o)
        o[k][i] = 0


def test_large_matching_streams_cannot_cover_a_mismatched_small_one():
    matrices = np.tile(np.eye(3), (96, 2, 4, 1, 1))
    matrices[:, :, 1] *= 0.001
    matrices[:, :, 1, 1, 1] *= 4
    assert r.data.prior.turns.turns(matrices.sum(2))["group"]["matched"]
    assert not r.data.prior.turns.turns(matrices)["group"]["matched"]
    record = {
        **{k: np.zeros((96, 2, 24)) for k in r.data.VIEWS},
        "values": np.zeros((96, 2, 2)),
        "norms": np.zeros((96, 2, 4, 11)),
        "forecast": np.zeros((96, 2, 6, 3)),
        "gram": matrices.sum(2),
        "streams": matrices,
    }
    bank = {k: dict.fromkeys(("own", "cross"), record) for k in ("first", "last")}
    pts, geo = r.analyze(bank, {k: {"eligible": True} for k in bank})
    assert not any(z["ok"] for z in pts.values())
    assert all(z["total"]["matched"] and not z["matched"] for z in geo.values())
