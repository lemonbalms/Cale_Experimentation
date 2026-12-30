"""Synthetic controls for signed transfer, native side effects and attribution."""

import itertools

import numpy as np
import pytest

from experiments.cale import pivot_palm_report as report

e = report.e
p = report.p


def test_shapley_matches_every_order_without_assuming_additivity():
    rng = np.random.default_rng(22)
    grid = {m: rng.normal(size=(9, 3)) for m in range(32)}
    got = e.shapley(grid)
    expected = {k: np.zeros_like(grid[0]) for k in got}
    for order in itertools.permutations(expected):
        i = 0
        for k in order:
            j = i | p.MASKS[k]
            expected[k] += grid[j] - grid[i]
            i = j
    for k, z in got.items():
        assert np.allclose(z, expected[k] / 120)


def test_tied_leader_and_unchanged_first_answer():
    y = np.array([[7.0, 0.0, 4.0, 0.0, 7.0, 32.0, 54.0, 7.0, 7.0]])
    assert e.metrics(y, 32, "A").tolist() == [[3.0, 0.0, 0.0]]
    assert e.metrics(y, 54, "C").tolist() == [[-3.0, 0.0, 0.0]]
    assert e.metrics(y, 34, "C").tolist() == [[-3.0, -3.0, 0.0]]


def test_parameter_geometry_counts_complement_and_rejects_large_residual():
    good = [1, 0, 0, 0, 1, -1, 0, -1, 1, 1, 0]
    a = {"shared": [good], "routed": [good[:] for j in range(256)]}
    a["routed"][3][-1] = 1
    rec = e.data.geometry(a, list(range(8)))
    assert rec["others"]["total"] == 1 and rec["others"]["individual"]["total"] == 248
    assert not rec["eight"]["valid"] and rec["others"]["valid"]
    assert not rec["routed"]["valid"] and rec["shared"]["valid"]


def test_selection_rejects_reranking_on_held_out_data():
    jobs = [
        [
            {"rank": [0] * 256} if i < 8 else {"selected": list(range(8))}
            for i in range(24)
        ]
        for j in range(3)
    ]
    assert e.data.ranking(jobs)[0] == list(range(8))
    jobs[2][-1]["selected"][-1] = 99
    with pytest.raises(ValueError):
        e.data.ranking(jobs)


def test_common_shift_is_not_transfer_and_native_is_scored_on_own_side(monkeypatch):
    def read(jobs, i, *keys):
        row = np.zeros((96, 2, 9))
        # A host always stays put, C host starts at -2 then moves to +3.
        row[:, 0, 0] = 8
        if keys[0] == "edits":
            _, j, _, arm = keys[1].split(".")
            row[:, 1, 0] = -2 + 5 * int(j) - (4 if arm == "cut" else 0)
            if arm == "cut":
                row[:, 0, 0] = -6
        else:
            row[:, 1, 0] = -2 + 5 * int(keys[-2:] == ("scores", "31"))
        for side in (0, 1):
            v = row[0, side, 0]
            row[:, side, 5:] = [32, 34, v, 0] if v > 0 else [34, 32, 0, v]
        return row

    monkeypatch.setattr(e.data, "read", read)
    paths = {a + "." + k: {"matched": True} for a in p.DIRECT for k in p.PATHS}
    ctx = {"valid": True, "paths": paths}
    r, t = e.evaluate(
        None,
        9,
        "A",
        np.broadcast_to([32, 34], (96, 2)),
        ctx,
        {key: {"valid": True} for key in p.BANKS},
    )
    assert (t["held.change.all.pair"] == 0).all()
    assert (t["held.level.all.pair"] == 4).all()
    assert (t["native.all.pair"] == 14).all()
    assert report.tally(r) == 990
    assert r["tests_by_arm"]["native.all"]["pair"]["verdict"]["pos"]
    assert not r["tests_by_arm"]["held.change.all"]["pair"]["verdict"]["pos"]
