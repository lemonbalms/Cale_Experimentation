"""Exercise conditional controls, matched reversals and full native decisions."""

import numpy as np
import pytest

from experiments.cale import pivot_walnut_data as data
from experiments.cale import pivot_walnut_report as r


def row():
    host = np.tile([1.0, 2.0, 0.0, 2.0, 1.0, 0.0, 32.0], (96, 1))
    peer = np.tile([0.0, -2.0, 1.0, -2.0, 0.0, 0.0, 34.0], (96, 1))
    s = {k: host for k in data.KEYS}
    for k in ("PT", "PTR"):
        s[k + ".skip"] = s[k + ".joint"] = peer
        s[k + ".m7"] = s[k + ".m3"] = peer
    # Both rotations keep the starting state.
    for k, (a, b, _) in r.p.EDGES.items():
        for t in r.p.NULLS:
            for u in r.p.CORNERS:
                s[f"{k}.{t}.{u}"] = s[a + "." + u]
    for k, (a, b) in data.MIX_EDGES.items():
        for t in r.p.NULLS:
            s[k + "." + t] = s[a]
    for k in r.p.MIXED:
        for v in r.p.NULLS:
            s["reader." + v + "." + k] = s[k + ".skip"]
    return s


def test_interaction_and_complement_have_distinct_start_points():
    s = row()
    z = r.changes(s, True)
    assert z.shape == (96, 193, 3, 5)

    def effect(k):
        return z[:, r.NAMES.index(k)]

    assert not z[:, :, 1:].any()
    assert np.all(effect("P_PT.follow")[:, 0, 4] == 1)
    assert np.all(effect("PT_P.follow")[:, 0, 4] == -1)
    assert np.all(effect("T_given_P.follow")[:, 0, 4] == 1)
    assert np.all(effect("R_given_PT.follow")[:, 0, 4] == 0)
    assert np.all(effect("PT.m13")[:, 0, 2] == 1)
    assert np.all(effect("PT.m31")[:, 0, 2] == -1)
    assert np.all(effect("delta.PT")[:, 0, 2] == -1)
    assert np.array_equal(
        r.changes(s, False)[:, r.NAMES.index("P_PT.follow"), 0, 4], -np.ones(96)
    )
    s["reader.actual.host"] = s["PT.skip"]
    assert np.all(r.changes(s, True)[:, r.NAMES.index("delta.PT"), 0, 2] == -2)


def test_full_trajectory_requires_all_four_strict_wins_on_same_input():
    s = row()
    s["PT.write"] = s["PT.write"].copy()
    s["PT.write"][0, 0] = 0
    z = r.changes(s, True)
    summary = r.describe([s] * 8, [z] * 8, True)
    assert summary["patterns"]["PT"] == {"count": 760, "stems": 95, "ends": [380, 380]}
    # The additional tie above affects only the unrotated write.
    assert summary["destinations"]["PT_P"]["follow"] == [0, 768, 768]
    assert summary["destinations"]["P_PT"]["peer"] == [768, 0, 0]
    assert summary["disagreement"]["PT"]["scale"] == 768
    assert summary["reader_flips"]["PT"] == [768, 0, 0]
    assert summary["scores"]["PT.skip"]["transfers"] == 768
    assert np.array(summary["intervals"])[
        :, r.NAMES.index("PT_P.skip"), 2
    ].tolist() == [-1, -1]


def test_disagreements_classified_by_independent_restoration():
    flags = np.array(
        [[0, 0, 0, 1, 1, 1], [1, 0, 1, 1, 0, 1], [0, 1, 1, 1, 1, 1], [1, 1, 1, 0, 1, 1]]
    )
    assert r.partition(flags) == {
        "scale": 1,
        "gate": 1,
        "either": 1,
        "both": 1,
        "different": 4,
        "gain": 3,
        "loss": 1,
        "offset": 1,
        "same_peer": 2,
    }


def test_gate_is_local_and_blocks_dependent_contrasts():
    geo = {k: {"matched": True} for k in (*r.p.EDGES, *data.MIX_EDGES)}
    geo["H_T"]["matched"] = False
    geo["PTR.m37"]["matched"] = False
    allowed = dict(zip(r.NAMES, r.allowed(True, geo, False), strict=True))
    assert not any(
        allowed[k]
        for k in ("H_T.skip", "T_given_P.follow", "PTR.m37", "delta.PT", "erase.host")
    )
    assert all(allowed[k] for k in ("P_PT.skip", "PTR.m73", "T_given_PR.skip"))
    assert not r.allowed(False, geo, True).any()


def test_respects_held_streams_and_small_worker_controls():
    m = np.tile(np.eye(3), (96, 2, 1, 1))
    assert data.dose(m, "mixed")["matched"]
    m[1::3, 0, 0, 1] = 0.1
    assert not data.dose(m, "mixed")["matched"]
    x = np.zeros((96, 2, 4, 3, 3))
    x[:, :, 3] = np.eye(3)
    assert data.dose(x, "S")["matched"]
    assert not data.dose(x * 0, "U")["matched"]
    with pytest.raises(Exception, match="unmoved stream"):
        data.dose(x, "P")
