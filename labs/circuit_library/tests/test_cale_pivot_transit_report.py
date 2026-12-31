"""Validate the serial contrasts, including incomplete and redundant paths."""

import numpy as np

from experiments.cale import pivot_transit as p
from experiments.cale import pivot_transit_report as r


def test_interleave_matches_raw_identifiers():
    jobs = []
    for j in range(3):
        a = np.zeros((32, len(p.ARMS), 64, 9))
        a[..., 0] = j
        a[..., 1] = np.arange(32)[:, None, None]
        a[..., 2] = np.arange(len(p.ARMS))[None, :, None]
        a[..., 3] = np.arange(64)
        jobs.append({"rows": [{"scores": row} for row in a]})
    z = r.arrange(jobs)
    for ctx, s, group, q, place, w in np.ndindex(2, 192, 2, 2, 2, 2):
        n = ctx * 16 + (s // 96) * 8 + 4 * group + 2 * w + q
        assert p.ROWS[n] == (ctx, (s // 96) * 12 + group * 8 + 2 * w + q)
        assert z[ctx, 19, s, group, q, place, w, :4].tolist() == [
            s % 3,
            n,
            19,
            (s % 96 // 3) * 2 + place,
        ]


def test_losing_one_choke_point_is_not_serial():
    a = np.ones(192)
    raw = {k: 0 * a for k in p.ARMS}
    for k in ("late", "early0.only", "early0.38.only", "late.38.only"):
        raw[k] = a
    assert len(r.tests(raw)) == len(p.TESTS) == 15
    assert all(v.min() > 0 for v in r.tests(raw).values())
    raw["early0.38.closed"] = a
    assert [k for k, v in r.tests(raw).items() if v.min() <= 0] == [
        "interrupt",
        "sendMore",
    ]
    raw["early0.38.closed"] = 0 * a
    raw["early1.38.only"] = a
    assert [k for k, v in r.tests(raw).items() if v.min() <= 0] == ["overOther"]


def test_serial_contribution_can_be_reliable_and_smaller_than_half():
    a = np.ones(192)
    raw = {k: 0 * a for k in p.ARMS}
    raw.update(
        {
            "late": a,
            "early0.only": 0.7 * a,
            "early0.38.only": 0.4 * a,
            "late.38.only": 0.6 * a,
        }
    )
    assert [k for k, v in r.tests(raw).items() if v.min() <= 0] == ["overFull"]


def test_margins_and_decision_counts_are_independent():
    y = np.zeros((len(p.ARMS), 192, 2, 2, 2, 2, 9))
    y[..., 0, :] = [4.0, 3.0, 2.0, 11, 12, 4.0, 3.0, 0, 1]
    y[..., 1, :] = [7.0, 1.0, 2.0, 11, 13, 7.0, 2.0, 0, 1]
    for k in ("late", "early0.only", "late.38.only", "early0.38.only"):
        y[p.ARMS.index(k)] = y[0, ..., ::-1, :]
    draws = np.ones((3, 192)) / 192
    result = r.summaries(y, draws)
    assert result["eligible"] and result["near"]["serial"] and result["far"]["dominant"]
    assert result["decisions"]["late"]["reverse"] == 0
    y[0, :8, 0, 0, 0, 0] = [1.0, 3.0, 2.0, 12, 13, 3.0, 2.0, 2, 1]
    result = r.summaries(y, draws)
    assert not result["eligible"] and not result["near"]["serial"]
    assert result["bad"] == [[0, 0, 0, 0, 0]]
    assert result["decisions"]["late"]["gained"] == 8
