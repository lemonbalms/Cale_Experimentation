"""Synthetic counterexamples, held-out validation, and cutoff semantics."""

import json

import numpy as np
import pytest

from experiments.cale import pivot_funnel_report as r

p = r.p


def test_subset_needs_complement_and_matched_positions():
    e = {k: np.zeros(192) for k in (*p.arms_at(39), "sumMix")}
    errors = {k: np.zeros(192) for k in r.STAGES}
    for k, v in {
        "source": 10,
        "rest": 7,
        "p123": 6,
        "pOff": 4,
        "residue": 3,
        "p1": 5,
        "p23": 4,
        "b1": 4,
        "a1": 1,
        "c1": 2,
        "pairOnly": 4,
        "pairStop": 1,
        "38AttOnly": 7,
        "38AttStop": 1,
    }.items():
        e[k][:] = v
    for cut in r.CUTS:
        if cut != "38Att":
            e[cut + "Stop"][:] = 6
    v = r.assess(r.hypotheses(e, errors), True)
    assert {"38Att", "selective", "p1", "p123", "closure", "b1", "serial"} <= set(
        v["passed"]
    )
    assert "p23" not in v["passed"]
    assert sum(map(len, v["tests"].values())) == 112
    e["c1"][:] = 5
    e["39AttStop"][:] = 0
    e["residue"][:] = 4
    g = r.assess(r.hypotheses(e, errors), True)
    assert g["failed"]["p1"] == ["control"]
    assert g["failed"]["selective"] == ["under39Att"]
    assert g["failed"]["p123"] == ["leaveOut"]
    assert not r.assess(r.hypotheses(e, errors), False)["passed"]


def test_only_two_historical_patterns_cannot_support_mediation():
    flags = {k: np.zeros((192, 2, 2, 2), bool) for k in p.ARMS}
    rows = {k: {} for k in p.ARMS}
    s = flags["late.source"]
    s[3, 0, 1, 0] = True
    s[134, 0, 1, 0] = True
    for k in ("38AttOnly", "38MlpStop"):
        flags["late." + k][:] = s
    out = r.overlap(flags, rows, "late", True)
    assert out["pattern"] and not out["passed"]
    assert rows["late.38AttOnly"]["mediated"] == 2
    flags["late.38AttStop"][3, 0, 1, 0] = True
    assert not r.overlap(flags, rows, "late", True)["pattern"]
    s[:96] = False
    assert not r.overlap(flags, rows, "late", True)["bothBlocks"]


def example():
    a = np.zeros((len(p.OLD), 2, 16))
    a[..., 8] = 1
    a[:, :, 5] = 1
    a[0, :, 3] = [32, 40]
    a[1, :, 3] = [40, 32]
    a[0, 1, 7] = 1
    a[1, 0, 7] = 1
    a[0, :, 0] = [1, 0]
    a[1, :, 0] = [0, 1]
    a[0, :, 10] = [0, 1]
    a[1, :, 10] = [1, 0]
    a[:, :, 11:] = a[:, :, [0, 1, 2, 9, 10]]
    a[2, :, 0] = [1, 0]
    a[2, :, 11] = [0.99, 0]
    return a


def test_precision_and_third_token_are_distinguished():
    a = example()

    def inspect():
        return r.case_data(a, p.OLD, "late", True, [2, 1, 1, 0], "FCDEIA", 1)

    out = inspect()
    assert out["exact"] and out["competitor"] == 40
    assert out["nativeGap"]["arithmetic"] == [0, 1]
    assert np.isclose(out["highGap"]["arithmetic"][0], -0.01)
    a[1, 0, 3] = 41
    assert "nativeGap" not in inspect()
    a[1, 0, 3] = 40
    a[1, 0, 6] = 1
    assert not inspect()["exact"]


def test_check_exact_replay_metadata_and_scores():
    row = {"ids": [1, 2, 3], "nativeHash": "q", "rivals": [1, 2], "rivalTies": [False]}
    trial = dict(row, scores=np.zeros((len(p.OLD), 64, 16)))
    ref = dict(row, scores=np.zeros((len(p.prev.ARMS), 64, 11)))
    r.verify.compare(trial, ref)
    trial["scores"][p.OLD.index("late.38AttStop"), 4, 2] = 1
    with pytest.raises(ValueError, match="historical scores"):
        r.verify.compare(trial, ref)
    with pytest.raises(ValueError, match="historical identity"):
        r.verify.compare(dict(trial, nativeHash="x"), ref)


def test_wrong_readout_must_fail():
    ids = np.tile([2, 3, 4], (64, 1))
    v = [7, 6, 5, 2, 3, 7, 6, 0, 1, 6, 5, 7, 6, 5, 6, 5]
    row = {
        "ids": ids.tolist(),
        "nativeHash": "7" * 64,
        "rivals": [[3, 4]] * 64,
        "rivalTies": [False] * 64,
        "scores": np.tile(v, (len(p.OLD), 64, 1)).astype(float),
    }
    r.verify.scores(row, ids, p.OLD, 0)
    row["scores"][-1, 0, 11] = 7.1
    with pytest.raises(ValueError, match="readout precision"):
        r.verify.scores(row, ids, p.OLD, 0)


def test_anchors_including_all_old_score_cells():
    path = p.ROOT / "pivot-funnel.json"
    if not path.is_file():
        pytest.skip("private scores absent")
    doc = json.loads(path.read_bytes())
    assert doc["spec"] == p.spec()
    for j in range(3):
        _, seal, before = r.verify.validate(p.ROOT, j)
        assert doc["sources"][j] == seal and doc["prior"][j] == before
    assert doc["count"] == 920
