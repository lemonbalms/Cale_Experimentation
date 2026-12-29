"""Preserve the exact sample, direction controls and paired failures."""

from copy import deepcopy

import numpy as np
import pytest

from experiments.cale import atlas_plan as p
from experiments.cale import atlas_report as a


def test_frozen_calibration_and_two_independent_samples():
    frozen = p.inputs()
    origins = set()
    for j in range(3):
        shard = p.preflight.read(p.ROOT / f"atlas-224/calib-{j}.json")
        assert p.lab_plan.digest(shard) == frozen["calibration"]["records"][str(j)]
        for pair, items in shard["members"].items():
            assert len(items) == 16 and all(p.PAIRS[k % 6] == pair for s, k in items)
            origins.update(tuple(x) for x in items)
    assert origins == {(s, k) for s in p.prev.COHORTS["222"] for k in range(48)}
    assert len(p.history()) == 10512
    for s in p.SEEDS:
        rows = p.generate(s)
        c = frozen["panels"][str(s)]
        assert p.contract(s, rows, c["inputs"]) == c and c["inputs"]["lengths"] == [94]
        for k in range(48):
            pair = rows[16 * k]["letters"][:2]
            assert pair == p.PAIRS[k % 6]
            assert p.WRONG[pair][0] == pair[0] and p.WRONG[pair][1] != pair[1]
            assert ("star" in p.methods(pair)) == ("A" not in pair)
            assert not set(rows[16 * k]["list"]) & set(rows[16 * k + 12]["list"])


def fixture():
    y = np.zeros((48, 16), dtype=int)
    y[:, :2] = [[1, 2], [1, 3], [2, 3]] * 16
    y[:, 4] = y[:, 1]
    y[:, 5] = y[:, 0]
    new = np.eye(4)[y[:, 1]]
    old = np.eye(4)[y[:, 0]]
    z = {k: old.copy() for k in (*p.ARMS, "l", "paired")}
    for key in (
        "add",
        "paired",
        "u.keep",
        "u.rescue",
        "v.block",
        "w.block",
        "u.block0",
        "u.block1",
    ):
        z[key] = new.copy()
    signal = {"length": [[1.0]], "cos": [[[0.1]], [[0.2]]], "error": 0.0}
    log = {
        "prefix23": [0, 0],
        "outside24": [0, 38],
        "only_u": False,
        "edit": signal,
        "block": signal,
        "keep": signal,
        "wrong_ratio": 1.002,
    }
    return z, y, [deepcopy(log) for _ in range(48)]


def test_distinguish_wrong_destination_retention_and_path_failures():
    z, y, logs = fixture()
    r = a.assess(z, y, logs)
    assert r["path"] and r["joint"]["all_four"] == 48 and len(r["tests"]) == 38
    q = a.assess(z | {"wrong": z["add"]}, y, logs)
    assert not q["specific"] and q["comparison"]["retained"] and not q["path"]
    assert not a.assess(z | {"v.keep": z["u.keep"]}, y, logs)["path"]
    logs[0]["wrong_ratio"] = 1.021
    assert not a.assess(z, y, logs)["specific"]
    with pytest.raises(ValueError, match="restoration"):
        a.assess(z | {"u.revert": z["add"]}, y, logs)


def test_compare_uses_full_denominator_including_ties():
    z, y, _ = fixture()
    z["add"][:4] = 0
    assert a.compare(z["add"], z["paired"], y)["retained"]
    z["add"][4] = 0
    assert a.compare(z["add"], z["paired"], y) == {
        "n": 48,
        "new": 43,
        "reference_new": 48,
        "lost": 5,
        "gained": 0,
        "retained": False,
    }
