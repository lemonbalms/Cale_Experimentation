"""Known conditional effects and end-to-end tests on synthetic tensor summaries."""

import copy
import json

import numpy as np
import pytest
from test_cale_pivot_clove_audit import audit, direct, intervals

from experiments.cale import pivot_clove_report as r

p = r.p


def test_conditional_rotations_start_at_their_own_cell():
    assert r.targets("R1") == ("only", "ref", "R1.plus", "R1.minus")
    assert r.targets("offU1") == ("offrest", "h22", "offU1.plus", "offU1.minus")
    assert r.targets("near") == ("ref", "h22", "h21", "h23")
    assert r.targets("offR0") == ("offempty", "offrest", "offR0.plus", "offR0.minus")


def test_intervals_use_fractional_ranks_for_shared_stem_indices():
    z = np.arange(96, dtype=float).reshape(96, 1)
    weights = r.old.draws(p.SEED)
    expected = np.quantile((weights @ z) / 96, [0.025, 0.975], axis=0)
    report = {"labels": ["x"], "interval": expected}
    intervals({"x": z}, report, weights)
    expected[0, 0] += 0.01
    with pytest.raises(AssertionError):
        intervals({"x": z}, report, weights)


def test_moderation_uses_a_paired_difference_and_both_gates():
    values = {k: {"x": np.full(96, v)} for v, k in enumerate(p.MODES)}
    gates = {k: k != "offR0" for k in p.PROBES}
    result = r.effect(values, gates)
    assert np.array_equal(result["joint.x"], result["R1.x"] - result["R0.x"])
    assert np.array_equal(result["crossU1.x"], result["offU1.x"] - result["U1.x"])
    assert not gates["offjoint"] and not gates["crossR0"] and gates["joint"]


def example(job):
    start = 0
    words = p.pairs()[start + job : 96 : 3]

    def sample(w, mode, route):
        c = ord(w[-1]) - 65
        winner = 32 + c
        gap = 7 if mode == "h22" and route != "resetP" else 10
        y = [0, 0, 0, 0, 1]
        y[c] = gap
        return [*y, winner, ord(w[0]) - 33, gap, 1]

    z = np.array([[1, 0, 0], [1, 0, 0]])
    signal = {k: [z.tolist()] * 32 for k in p.MODES}
    for k in p.MODES:
        if k == "h22":
            signal[k] = [[[1, -1, 1], [1, 0, 0]]] * 32
    points = {
        k: {rt: [sample(w, k, rt) for pair in words for w in pair] for rt in p.ROUTES}
        for k in p.MODES
    }
    return {
        "geometry": {
            k: np.tile(np.eye(3), (2, 2, 1, 1)).tolist() for k in r.data.GEOMETRY
        },
        "signals": signal,
        "precision": {k: [[0, 0]] * 64 for k in p.MODES},
        "scores": points,
        "calls": [[1, 0]] * 99,
    }


def test_consistent_raw_rows_and_all_reconstructed_tests():
    rows = [example(j) for j in range(3)]
    for j, row in enumerate(rows):
        first = np.array([ord(w[0]) - 33 for pair in p.pairs()[j:96:3] for w in pair])
        r.data.validate(row, first)
    x, frame = r.collect(rows, 1)
    test = r.old.test_effects(x, frame["gates"], np.ones((2, 96)))
    vals = test["verdict"]
    assert (
        vals["h22.signal.P"] == vals["near.A.live.gap"] == vals["h22.C.viaP.gap"] == -1
    )
    assert vals["h22.C.resetP.gap"] == 0 and vals["h22.A.live.strict"] == 0
    assert frame["paired"]["h22"]["live"] == {"pairs": 96, "lost": 0, "gained": 0}
    entries, gates = direct([{"rows": [None, row]} for row in rows], 1, frame)
    assert audit(entries, gates, test) * 16 == p.TAILS
    json.dumps(frame, allow_nan=False)


@pytest.mark.parametrize(
    "kind", ["calls", "geometry", "precision", "scores", "signals"]
)
def test_incomplete_or_inconsistent_checkpoint_fails(kind):
    row = copy.deepcopy(example(0))
    if kind == "calls":
        row[kind].pop()
    if kind == "geometry":
        row[kind]["R1"][0][1][0][1] = 4
    if kind == "precision":
        row[kind]["ref"][0][1] = 2
    if kind == "scores":
        row[kind]["ref"]["live"][0][-1] = 1000
    if kind == "signals":
        row[kind]["h22"][0][0][1] = 500
    first = np.array([ord(w[0]) - 33 for pair in p.pairs()[:96:3] for w in pair])
    with pytest.raises(ValueError):
        r.data.validate(row, first)
