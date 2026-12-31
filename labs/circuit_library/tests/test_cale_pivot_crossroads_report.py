"""Guard all 544 preregistered contrasts, eligibility, rank scores and tie handling."""

import json

import numpy as np
import pytest

from experiments.cale import pivot_crossroads_report as r

p = r.p


def test_bootstrap_counts_preserve_both_blocks_and_exact_dyadic_totals():
    draws = r.stats.old.draws(p)[:32]
    counts = r.resample_counts(draws)
    assert np.array_equal(counts / 192, draws)
    loss = np.arange(192) / 256
    assert np.array_equal(counts @ loss, [sum(row * loss) for row in counts])
    counts[0, :96] = 0
    with pytest.raises(ValueError, match="bootstrap counts"):
        r.resample_counts(counts / 192)


def test_common_competitor_diagnostic_rejects_ties_and_third_winners():
    a = np.zeros((len(p.ARMS), 2, 11))
    i = p.ARMS.index("late.source")
    a[..., 8] = 1
    a[:, 1, 7] = 1
    a[i, :, 7] = [1, 0]
    a[0, :, 3] = [32, 45]
    a[i, :, 3] = [45, 32]
    a[:, :, 5] = 1
    a[0, :, 0] = [1, 0]
    a[i, :, 0] = [0, 1]
    a[0, :, 10] = [0, 1]
    a[i, :, 10] = [1, 0]
    assert r.duel(a, "late")[:2] == [[1, -1], [-1, 1]]
    a[i, 1, 3] = 46
    assert r.duel(a, "late") is None
    a[i, 1, 3] = 32
    a[i, 0, 6] = 1
    assert r.duel(a, "late") is None


def test_rival_uses_one_fixed_identity_per_direction():
    # The first wording's leading rival is X, the second wording's is Y.
    # Using each donor's strongest rival would hide the two unequal gaps.
    y = np.zeros((2, 2, 11))
    y[..., 0] = [8, 10]
    y[0, :, 9:] = [[7, 4], [5, 9]]
    y[1, :, 9:] = [[5, 4], [5, 8]]
    actual, goal = r.margin(y, "rival")
    assert actual.tolist() == [[1, 1], [3, 2]]
    assert goal.tolist() == [10 - 5, 8 - 4]


def test_incompatible_winner_or_different_rival_rejected():
    ids = np.tile([2, 3, 4], (64, 1))
    row = {
        "nativeHash": "a" * 64,
        "ids": ids.tolist(),
        "rivals": [[3, 4]] * 64,
        "rivalTies": [False] * 64,
        "scores": np.tile(
            [7, 6, 4, 2, 3, 7, 6, 0, 1, 6, 4], (len(p.ARMS), 64, 1)
        ).tolist(),
    }
    r.validate_scores(row, ids, 0)
    with pytest.raises(ValueError, match="best non-target"):
        r.validate_scores(row, ids, 1)
    row["scores"][-1][7][-1] = 3
    with pytest.raises(ValueError, match="repeated rival"):
        r.validate_scores(row, ids, 0)


def test_distinct_serial_position_and_rival_origin_gates():
    e = {k: np.zeros(192) for k in p.ARMS}
    for k, v in {
        "source": 10,
        "early": 8,
        "earlyOff": 3,
        "source38": 8,
        "sourceStop": 1,
        "early38": 7,
        "earlyStop": 2,
        "line": 5,
        "rest": 3,
        "allOff": 7,
        "all": 3,
        "earlyAtt": 7,
        "earlyMlp": 1,
    }.items():
        e["late." + k][:] = v
    e["markers.source"][:] = 11
    y = np.zeros((96, 192, 2, 2, 2, 2))
    y[p.ARMS.index("weight7")] -= 1
    out = r.inference(e, y, True)
    assert len(out["tests"]) == 136
    wins = out["passed"]
    assert {
        "late.serial",
        "late.half",
        "late.line",
        "late.allOff",
        "late.earlyMlp",
        "weight7",
    } <= set(wins)
    assert not {
        "specific",
        "late.rest",
        "late.all",
        "late.earlyAtt",
        "markers.serial",
    }.intersection(wins)
    assert not r.inference(e, y, False)["passed"]
    y[p.ARMS.index("weight15")] -= 1
    assert "weight7" not in r.inference(e, y, True)["passed"]


def test_mixed_blocks_and_ties_remain_in_denominators():
    a = np.zeros((1, 192, 2, 2, 2, 2, 11))
    a[..., 0] = a[..., 5] = a[..., 8] = 1
    assert r.eligibility(a)["eligible"]
    a[0, :8, 1, 0, 0, 0, 6] = 1
    a[0, :8, 1, 0, 0, 0, 8] = 2
    x = r.eligibility(a)
    assert not x["eligible"] and x["minQuarter"] == 16 and x["minWins"] == 88
    v = np.ones(192)
    v[130] = -100
    assert not r.stats.sign(v)["pass"]


def test_maintaining_a_reversal_is_distinct_from_mediating_it():
    a = np.zeros((len(p.ARMS), 192, 2, 2, 2, 2, 11))
    a[..., 8] = 1
    a[:, 19, 1, 1, 0, 0, 7] = 1
    for k in ("source", "early", "earlyOff", "allOff", "allOff38"):
        a[p.ARMS.index("late." + k), 19, 1, 1, 0, :, 7] = [0, 1]
    v, _ = r.decisions(a)
    assert v["late.early"]["shared"] == 1 and v["late.early"]["mediated"] == 0
    assert v["late.allOff"]["mediated"] == v["late.allOff38"]["retained"] == 1
    assert v["late.allOff38"]["blocks"] == [1, 0]


def test_raw_anchors_and_sealed_inputs():
    path = p.ROOT / "pivot-crossroads.json"
    if not path.is_file():
        pytest.skip("private scores absent")
    doc = json.loads(path.read_bytes())
    assert doc["spec"] == p.spec()
    assert [r.validate(p.ROOT, i)[1] for i in range(3)] == doc["sources"]
    assert doc["count"] == 544
