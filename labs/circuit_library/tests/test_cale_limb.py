"""Run all scoring gates on synthetic endpoints before looking at edited outcomes."""

from copy import deepcopy

import numpy as np
import pytest

from experiments.cale import limb_audit
from experiments.cale import limb_plan as p
from experiments.cale import limb_report as a


def test_frozen_probe_and_fresh_layouts():
    assert len(p.history()) == 10704
    old = limb_audit.main(p.ROOT)
    assert p.lab_plan.digest(old) == p.PROBE
    assert old["summary"]["g"]["lists"] == [0, 48, 0]
    for s in p.SEEDS:
        rows = p.generate(s)
        c = p.inputs()[str(s)]
        assert c == p.contract(s, rows, c["input"]) and c["input"]["lengths"] == [94]
        for k in range(48):
            q = rows[4 * k : 4 * k + 4]
            assert len({x["question"] for x in q}) == 1
            assert q[0]["letters"][:2] == p.PAIRS[k % 6]
            assert q[0]["options"][:2] == q[2]["options"][1::-1]
            assert (
                q[0]["prompt_gold"]
                == q[3]["prompt_gold"]
                != q[1]["prompt_gold"]
                == q[2]["prompt_gold"]
            )


def fixture():
    x = np.array([[ord(a) - 65, ord(b) - 65] for a, b in p.PAIRS] * 16)
    y = np.column_stack([x, x[:, ::-1]])
    old, new = np.eye(4)[x[:, 0]], np.eye(4)[x[:, 1]]
    z = {k: old.copy() for k in p.ARMS}
    for k in (
        "1",
        "2",
        "plus",
        "cut.undo",
        "late.off",
        "late.rescue",
        "cut.rot0",
        "cut.rot1",
        "cut.v",
        "cut.w",
    ):
        z[k] = new.copy()
    for key in z:
        if key[0] in "ut" and key[1:].isdigit() and int(key[1:]) & 1:
            z[key] = new.copy()
    log = {
        "wrong_input": 1.001,
        "wrong_output": 0.999,
        "changed": {k: [0, 1, 0 if k in "rg" else 38] for k in "ragehz"},
    }
    for mode in p.MODES:
        log[mode] = {"length": [[1.0]], "cos": [[[0.2]], [[0.25]]], "error": 0.0}
        for key in ("v", "w"):
            log[mode + "." + key] = [1.0, 1.0]
    return [{"checks": deepcopy(log)} for _ in range(96)], y, z


def test_all_paired_backgrounds_can_fail_even_if_both_endpoints_pass():
    rows, y, z = fixture()
    assert len(p.ARMS) == len(set(p.ARMS))
    assert len(a.pairs("r", "u")) == 16 and len(a.pairs("r", "t")) == 2
    r = a.assess(rows, y, z)
    assert all(r["verdict"].values())
    assert r["descriptive"]["r"]["gained"] == 96 * 16
    z["u11"] = z["u10"]
    r = a.assess(rows, y, z)
    assert r["verdict"]["endpoints"] and not r["verdict"]["residual"]
    assert not r["tests"]["r.choice.u11_vs_u10"]["pass"]


def test_unmatched_displacement_and_early_leakage_fail_independently():
    rows, y, z = fixture()
    rows[0]["checks"]["pass.w"][0] = 1.03
    v = a.assess(rows, y, z)["verdict"]
    assert v["selective"] and not v["endpoints"]
    rows[1]["checks"]["changed"]["a"][0] = 1
    v = a.assess(rows, y, z)["verdict"]
    assert not v["suffix_transport"] and not v["selective"]


def test_baseline_or_restoration_score_drift_is_fatal():
    _, _, z = fixture()
    r = {"scores": {k: v[0].tolist() for k, v in z.items()}, "prefix": [0] * 4}
    prior = deepcopy(r)
    a.data.replay(r, prior)
    for k in (
        "late.on",
        "late.off",
        "cut.undo",
        "pass.undo",
        "late.rescue",
        "late.reset",
        "0",
        "1",
    ):
        v = deepcopy(r)
        v["scores"][k][0] += 1
        with pytest.raises(ValueError, match="replay"):
            a.data.replay(v, prior)
