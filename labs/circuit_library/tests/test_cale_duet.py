"""Synthetic single-path, complementary and substitutable mechanisms."""

import numpy as np
import pytest

from experiments.cale import duet_plan as p
from experiments.cale import duet_report as a
from experiments.cale import duet_route as r


def test_exact_replay_and_disjoint_frozen_input_sets():
    assert len(p.history()) == 10896
    assert p.lab_plan.digest(r.main(p.ROOT)) == p.PROBE
    assert len(set(p.ARMS)) == len(p.ARMS) == 40
    for seed in p.SEEDS:
        c = a.data.inputs()[str(seed)]
        assert c == p.contract(seed, p.generate(seed), c["input"]) and c["input"][
            "lengths"
        ] == [94]
    assert p.PRIMARY["pass.pair"] == r.select([27, 31])
    assert p.PRIMARY["cut.pair"] == r.select([27, 31], "0", "1")
    assert all(p.PRIMARY[k] == v for k, v in p.SECOND.items())


def fixture():
    y = np.array([[ord(a) - 65, ord(b) - 65] for a, b in p.PAIRS] * 16)
    y = np.column_stack([y, y[:, ::-1]])
    old, new = np.eye(4)[y[:, 0]], np.eye(4)[y[:, 1]]
    z = {k: old.copy() for k in p.ARMS}
    for k in (
        "u1",
        "1",
        "2",
        "undo.u1",
        "pass.27",
        "pass.31",
        "pass.pair",
        "cut.27",
        "cut.31",
        *("cut." + t for t in a.CONTROLS),
    ):
        z[k] = new.copy()
    rows = []
    for pair in p.PAIRS * 16:
        rec = {"wrong_pair": p.old.previous.WRONG[pair]}
        for i in p.TARGET:
            for key in ("pass", "cut"):
                rec[f"{key}.{i}"] = {
                    "length": [[1]],
                    "error": 0,
                    "cos": [[[0.25]], [[0.125]]],
                    "wrong": [1, 0.4],
                }
        rows.append({"checks": rec})
    return rows, y, z


def test_substitution_needs_every_control_and_distinct_same_item_incidence():
    rows, y, z = fixture()
    result = a.assess(rows, y, z)
    assert result["verdict"]["replacement"]
    for bg in a.CORNERS:
        assert result["verdict"][f"interaction.{bg}.negative"]
    rows[0]["checks"]["cut.31"]["wrong"][0] = 1.03
    bad = a.assess(rows, y, z)
    assert bad["verdict"]["pair"] and not bad["verdict"]["replacement"]
    rows[0]["checks"]["cut.31"]["wrong"][0] = 1
    z["pass.later"] = z["pass.pair"]
    assert not a.assess(rows, y, z)["verdict"]["selective"]


def test_complementarity_is_not_substitution_and_bypass_is_counted():
    rows, y, z = fixture()
    z["pass.27"] = z["l"]
    z["pass.31"] = z["l"]
    res = a.assess(rows, y, z)
    assert res["first"]["all"]["need_pair"] == 96
    assert res["verdict"]["interaction.closed.positive"]
    assert not res["verdict"]["replacement"]
    z["cut.pair"] = z["u1"]
    res = a.assess(rows, y, z)
    assert res["first"]["all"]["bypass"] == 96 and not res["verdict"]["pair"]


def test_disjoint_successes_never_count_as_redundant():
    _, y, z = fixture()
    z["pass.27"][::2] = z["l"][::2]
    z["pass.31"][1::2] = z["l"][1::2]
    marks = a.evidence(z, y, counts_only=True)
    assert marks["strict"].sum() == marks["either"].sum() == 0
    assert marks["only_27"].sum() == marks["only_31"].sum() == 48


def test_damaged_second_slot_restoration_rejected():
    _, _, z = fixture()
    r = {"scores": {k: v[0].tolist() for k, v in z.items()}, "prefix": [0] * 4}
    a.data.replay(r, r)
    r["scores"]["second.undo.u1"][0] += 1
    with pytest.raises(ValueError, match="undo"):
        a.data.replay(r, r)
