"""Check matched-stem effects, tie handling and exact contrasts."""

import numpy as np
import pytest

from experiments.cale import pivot_neighbor as p
from experiments.cale import pivot_neighbor_report as r


def test_jobs_stems_cues_and_placements_are_interleaved_once():
    jobs = []
    for job in range(3):
        y = np.zeros((24, 2, 64, 9))
        for i, arm, k in np.ndindex(24, 2, 64):
            y[i, arm, k, :4] = [job, i, arm, k]
        jobs.append({"rows": [{"scores": row} for row in y]})
    a = r.joined(jobs)
    assert a.shape == (2, 192, 3, 2, 2, 2, 9)
    for arm, s, c, q, x, w in np.ndindex(a.shape[:-1]):
        n = s % 96
        assert a[arm, s, c, q, x, w, :4].tolist() == [
            n % 3,
            12 * (s // 96) + 4 * c + 2 * w + q,
            arm,
            2 * (n // 3) + x,
        ]


def sample():
    y = np.zeros((192, 2, 2, 2, 2, 9))
    y[..., 0, :] = [4, 2, 1, 11, 12, 4, 2, 0, 1]
    y[..., 1, :] = [1, 4, 2, 12, 13, 4, 2, 2, 1]
    return y


def test_wins_and_reciprocal_exchanges_do_not_treat_ties_as_exact():
    orig = sample()
    arm = orig[..., ::-1, :].copy()
    arm[0, 0, 0, 0, 0] = [4, 4, 2, 12, 11, 4, 4, 0, 2]
    arm[1, 0, 0, 0] = orig[1, 0, 0, 0, 0]
    arm[2, 0, 0, 0, 0, 3] = 13
    flip, stats = r.outcomes(orig, arm)
    assert stats["asymmetric"] == 1536
    assert flip.sum() == stats["reverse"] == 1535
    assert stats["lost"] == 1535 and stats["gained"] == 1536
    assert stats["oneChange"] == stats["ties"] == 1 and stats["exact"] == 1533
    assert stats["targetTopTie"] == 1
    assert stats["byBlock"] == [767, 768]


def test_sign_excludes_zero_and_requires_both_blocks():
    v = np.zeros(192)
    v[4:52] = 1
    assert not r.sign(v)["pass"] and r.sign(v)["p"] == 2**-48
    v[-1] = 1
    assert r.sign(v)["pass"]
    v[-2] = -40
    assert not r.sign(v)["pass"]
    assert r.sign(np.zeros(192))["p"] == 1
    with pytest.raises(ValueError, match="per-stem"):
        r.sign(np.ones(193))


def test_a_real_joint_flip_is_needed_for_both_edge_tests():
    names = p.DIRECT + p.PATHS[2:]
    a = sample()
    y = np.repeat(a[None], len(names), axis=0)
    for k in ("late", "last34.only", "last35.only", "last35.closed", "read39.closed"):
        y[names.index(k)] = a[..., ::-1, :]
    draws = np.ones((4, 192)) / 192
    result = r.compare(y, names, True, draws)
    assert result["superior"] and result["repeated"]
    assert result["arms"]["late"]["near"]["transfer"]["value"] == 1
    assert result["arms"]["native"]["far"]["transfer"]["value"] == 0
    assert result["arms"]["late"]["near"]["swapped"] == 1536
    for metric in ("decision", "near", "far"):
        assert result["cuts"]["last34"][metric]["pass"]
        assert not result["cuts"]["last35"][metric]["pass"]
        assert not result["cuts"]["read39"][metric]["pass"]
    assert result["cuts"]["last34"]["both"] == 1536
    assert result["cuts"]["last35"]["both"] == 0
    assert not r.compare(y, names, False, draws)["cuts"]["last34"]["near"]["pass"]


def test_no_asymmetry_or_difference_is_never_a_success():
    a = sample()
    a[..., 1, :] = a[..., 0, :]
    y = np.repeat(a[None], len(p.DIRECT), axis=0)
    result = r.compare(y, p.DIRECT, True, np.ones((4, 192)) / 192)
    assert not result["repeated"] and not result["superior"]
    assert result["arms"]["late"]["near"]["transfer"]["value"] is None
    assert result["arms"]["late"]["rate"]["draws"] == 0


def test_eligibility_checks_each_quarter_and_placement():
    a = sample()
    a = np.repeat(a[:, :1], 3, axis=1)
    ok = a[..., 0, :].copy()
    a[..., 0, :] = a[..., 1, :]
    a[..., 1, :] = ok
    criteria = r.eligibility(a)
    assert len(criteria) == 48 and sum(v["ok"] for v in criteria) == 24
    a[:8, 0, 0, 0, 1, :] = a[:8, 0, 0, 0, 0, :]
    assert sum(v["ok"] for v in r.eligibility(a)) == 23
