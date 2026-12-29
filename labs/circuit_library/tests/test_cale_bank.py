"""Reject incomplete counts, answer leakage and bogus direction or path effects."""

from copy import deepcopy

import numpy as np
import pytest

from experiments.cale import bank_audit as a
from experiments.cale import bank_report as probe
from experiments.cale import bank_transfer as p


def test_recipient_and_donor_have_disjoint_numbers_and_opposite_correct_labels():
    seen = set()
    for s in p.SEEDS:
        rows = p.generate(s)
        c = p.inputs()[str(s)]
        assert c == p.contract(s, rows, c["inputs"]) and c["inputs"]["lengths"] == [94]
        for k in range(48):
            q = rows[16 * k : 16 * k + 16]
            for j in (0, 8):
                key = tuple(sorted(q[j]["list"]))
                assert key not in seen
                seen.add(key)
            assert not set(q[0]["list"]) & set(q[8]["list"])
            assert q[0]["cue"] != q[8]["cue"]
            for j in (0, 1):
                assert q[j]["letters"] == q[j + 12]["letters"]
                assert q[j]["prompt_gold"] == q[(j ^ 1) + 12]["prompt_gold"]
                assert q[j + 8]["prompt_gold"] != q[j + 12]["prompt_gold"]
    assert len(seen) == 384


def test_prefix_expert_mismatch_invalidates_mediation_even_if_scores_match():
    probe_data = probe.main(p.ROOT)
    assert probe_data == p.preflight.read(p.ROOT / "bank-audit.json")
    assert all(probe_data["decision"].values())
    rows = [
        r
        for j in range(3)
        for r in p.preflight.read(p.ROOT / f"bank-221/probe-{j}.json")["results"]
    ]
    y = np.array([r["prompt_gold"] for r in p.old.generate(280394)]).reshape(48, 16)[
        :24, :2
    ]
    rows = [rows[j * 8 + k] for k in range(8) for j in range(3)]
    assert probe.evaluate(rows, y)["decision"]["counts"]
    rows[0]["masks"]["1.swap"]["weights"] = 1 << 33
    result = probe.evaluate(rows, y)
    assert not result["decision"]["counts"] and result["decision"]["eligible"]


def fixture():
    y = np.zeros((96, 16), dtype=int)
    y[:, 1] = 1
    new = np.tile([1.0, 4.0, 0.0, 1.0], (96, 1))
    old = new[:, [1, 0, 2, 3]].copy()
    z = {key: old.copy() for key in (*p.ARMS, "0")}
    for k in (
        "other",
        "delta",
        "d.u.keep",
        "d.u.rescue",
        "d.v.block",
        "d.w.block",
        "d.u.block0",
        "d.u.block1",
    ):
        z[k] = new.copy()
    meta = {"length": [[1.0]], "cos": [[[0.1]], [[0.12]]], "error": 0.0}
    log = {
        "outside24": [0, 38],
        "prefix23": [0, 0],
        "only_u": False,
        "edit": meta,
        "block": meta,
        "keep": meta,
    }
    return z, y, [deepcopy(log) for _ in range(96)]


def test_whole_copy_additive_transport_and_path_can_fail_independently():
    z, y, logs = fixture()
    v = a.cross(z, y, logs, True)
    assert len(v["tests"]) == 44 and v["copy"] and v["add"] and v["path"]
    q = a.cross(z | {"other": z["same"]}, y, logs, True)
    assert not q["copy"] and q["path"]
    q = a.cross(z | {"drot0": z["delta"]}, y, logs, True)
    assert q["copy"] and not q["add"] and not q["path"]
    q = a.cross(z | {"d.v.keep": z["d.u.keep"]}, y, logs, True)
    assert q["add"] and not q["path"]
    assert not a.cross(z, y, logs, False)["path"]
    z["d.u.rescue"][3, 3] += 1
    with pytest.raises(ValueError, match="restore"):
        a.cross(z, y, logs, True)


def test_grid_eligibility_and_grouped_exactness_are_separate_decisions():
    root = p.ROOT
    before, _ = a.data.load(root, "base")
    rows, y, z = a.data.group(before, "222")
    assert a.data.arithmetic(rows, y, z)["passed"]
    rows[5]["masks"][2][1] = 1 << 11
    assert not a.data.arithmetic(rows, y, z)["passed"]
    assert a.data.grade(z, y)["passed"]
    z["12"][:24] = 0
    assert not a.data.grade(z, y)["passed"]


def test_replay_and_rejection_of_a_changed_shared_prefix():
    root = p.ROOT
    assert len(p.history()) == 10128
    result = a.main(root)
    assert result == p.preflight.read(root / "bank-transfer.json")
    base, _ = a.data.load(root, "base")
    changed, _ = a.data.load(root, "edit")
    _, _, ref = a.data.group(base, "223")
    rows, y, z = a.data.group(changed, "223")
    rows[8]["prefix"][4] = 1 << 27
    with pytest.raises(ValueError, match="prefix dependency"):
        a.assess(rows, y, z, ref)
    rows[8]["prefix"][4] = 0
    rows[5]["checks"]["cross"]["outside24"][0] = 1
    with pytest.raises(ValueError, match="changed earlier"):
        a.assess(rows, y, z, ref)


def test_descriptive_restriction_keeps_all_pairs_in_primary_counts():
    seed_pairs = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])
    y = np.tile(seed_pairs, (16, 8))
    # The donor has its target in the second slot.
    y[:, 12:14] = y[:, [1, 0]]
    z = {str(i): np.eye(4)[y[:, i]] for i in (0, 1, 12, 13)}
    z.update(same=z["0"].copy(), other=z["1"].copy(), delta=z["1"].copy())
    z["12"][0] = 0
    z["delta"][1] = 0
    v = a.describe(z, y, np.full(96, 0.3))
    assert v["four_originals_correct"] == v["both_copies_given_correct"] == 95
    assert v["new_after_add_given_correct"] == 94
    assert v["letters"]["AB"]["new_after_add"] == 16
    assert v["letters"]["AC"]["new_after_add"] == 15
