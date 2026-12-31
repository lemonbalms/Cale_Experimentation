"""Synthetic path controls for nested subsets, matched alternatives and restoration."""

import numpy as np
import pytest

from experiments.cale import pivot_littoral as p
from experiments.cale import pivot_littoral_report as r

core = r.core


def test_resampling_divides_once_at_an_exact_rounding_boundary():
    counts = np.ones((20, 192))
    counts[:, 0] = 0
    counts[:, 1] = 2
    scores = np.zeros((192, 2))
    scores[1:, :] = [0.442626953125, 0.0330810546875]
    out = r.paired_interval(counts / 192, scores)
    np.testing.assert_array_equal(out[:, 0], scores[1])
    np.testing.assert_array_equal(out[:, 2], scores[1])
    counts[0, 97] = 2
    with pytest.raises(ValueError, match="paired draws"):
        r.paired_interval(counts / 192, scores)


def fixture(ks, vs, scale=1):
    return np.array(
        [
            np.full(
                96,
                8.0
                - q
                * (1 + g)
                * scale
                * (vs in p.SITES[v])
                * (2 * (ks in p.SITES[k]) - 1),
            )
            for q, g, k, v in p.CORNERS
        ]
    )


def result(f, peer=None, eligible=True):
    d = core.measure(f, p)
    other = core.measure(peer if peer is not None else f * 0, p)
    return core.analyze(r.contrasts(d, other), eligible, design=p, judge=r.decisions)


def test_single_last_token_path_beats_controls_and_both_heads_are_separate():
    f = fixture(63, 63)
    out = result(f)
    for role in p.MODES:
        assert all(
            out["verdict"][role + ".path." + k]
            for k in ("active", "border", "tail", "last")
        )
        assert not out["verdict"][role + ".prev"]
        assert out["verdict"][role + ".peer.tail"]
        for edit in ("put", "back"):
            assert out["means"][role + "." + edit + ".half.tail"] == 1
    assert out["verdict"]["items"] and out["verdict"]["exceedsSibling"]
    tied = result(f, f)
    assert tied["verdict"]["both.path.last"] and not tied["verdict"]["both.peer.last"]
    assert not any(result(f, eligible=False)["verdict"].values())


def test_equal_subgroups_and_failing_parent_are_never_promoted():
    tied = result(fixture(63, 63) + fixture(62, 62))["verdict"]
    assert tied["both.path.tail"] and not tied["both.path.last"]
    assert not result(fixture(63, 63) + fixture(60, 60))["verdict"]["both.path.tail"]
    upstream = result(fixture(63, 63) + fixture(25, 25, 2))["verdict"]
    assert upstream["both.local.tail"] and upstream["both.local.last"]
    assert not upstream["both.path.border"] and not upstream["both.path.last"]
    cross = result(fixture(63, 44))
    assert cross["verdict"]["key.path.last"] and cross["verdict"]["value.sep"]
    assert cross["means"]["map.border.sep"] == 2
    assert not cross["verdict"]["both.path.border"]


def test_failed_restore_or_opposite_gate_blocks_selection():
    a = fixture(63, 63)
    idx = p.CORNERS.index
    a[idx((1, 0, "no_tail", "no_tail"))] = a[idx((1, 0, "all", "all"))]
    a[idx((1, 0, "none", "no_tail"))] = a[idx((1, 0, "none", "all"))]
    d = result(a)
    assert d["means"]["both.put.tail"] > 0 and d["means"]["both.back.tail"] == 0
    assert not d["verdict"]["both.path.tail"]
    for i, (_, g, _, _) in enumerate(p.CORNERS):
        if g:
            a[i] *= -1
    d = result(a)
    assert d["verdict"]["originalGate"] and not d["verdict"]["reversal"]
    assert not d["verdict"]["both.path.active"]


def test_joint_path_flags_match_items_instead_of_marginal_totals():
    f = core.measure(fixture(63, 63), p)
    f["flip"][:48] = -0.5
    other = {k: v[::-1] for k, v in f.items()}
    flags = r.paired(
        {(s, h): f if h == "7" else other for s in p.STAGES for h in ("7", "6")}
    )
    assert flags["sevenOnly"] == flags["sixOnly"] == 48 and flags["shared"] == 0
    assert flags["7.both.last"] == 48 and flags["7.both.prev"] == 0


def test_restore_and_secondary_damage_are_measured_on_the_same_items():
    y = np.zeros((96, 8))
    y[:, 0] = y[:, 4] = 1
    arrays = {k: y.copy() for k in p.NAMES}
    arrays[p.arm(7, 1, 0, "all", "all")][:3, 0] = 0
    arrays[p.arm(7, 1, 0, "prev", "prev")][0, 0] = 0
    arrays[p.arm(7, 1, 0, "no_prev", "no_prev")][2:4, 0] = 0
    assert core.recover(arrays, 7, p)["both.prev"] == {
        "lost": 3,
        "back": 2,
        "both": 1,
        "newLoss": 1,
    }
