"""Check matched detection, factorial identities, and winner accounting."""

import numpy as np
import pytest

from experiments.cale import pivot_juniper as p
from experiments.cale import pivot_juniper_data as d
from experiments.cale import pivot_juniper_effects as e
from experiments.cale import pivot_juniper_order as order


def grid():
    data = np.zeros((96, len(p.CELLS), 4))
    data[:, :, 0] = 10
    data[:, :, 1:] = 10
    return data


def test_open_removal_and_factors_have_different_backgrounds():
    scores = grid()
    arms = {
        k: {
            "scores": grid(),
            "geometry": {name: {"group": {"matched": True}} for name in p.PICKS},
        }
        for k in p.SOURCES
    }
    arms["pulse"]["scores"] = scores
    for k, x in {
        "native": 3,
        "product": 6,
        "gate": 1,
        "both": 5,
        "joint.open": 7,
        "joint.omit": 4,
        "joint.act": 4,
        "joint.up": 5,
    }.items():
        scores[:, p.CELLS.index(k), 1] -= x
    changed, _ = e.effects(scores)
    for k, x in {
        "product": 3,
        "gate": -2,
        "both": 2,
        "gate_last": -1,
        "joint.open": 4,
        "joint.remove": 2,
        "joint.act": 1,
        "joint.up": 2,
        "joint.interaction": 1,
        "joint.act_minus_up": -1,
    }.items():
        assert (changed[k][:, 0] == x).all()

    def verdict(valid=True):
        return e.evaluate(arms, "pulse", valid)[0]["verdict"]["joint.open"]

    assert verdict()["specific.positive"]
    assert not any(verdict(False).values())
    arms["pulse"]["geometry"]["joint"]["group"]["matched"] = False
    assert not verdict()["specific.positive"] and verdict()["positive"]
    arms["pulse"]["geometry"]["joint"]["group"]["matched"] = True
    scores[:, p.CELLS.index("joint.plus"), 1] = 3
    assert not verdict()["specific.positive"]
    arms["pulse.minus"]["scores"][:, p.CELLS.index("joint.open"), 1] += 4
    assert not verdict()["positive"]


def test_one_bad_block_or_wording_prevents_a_joint_claim():
    x = np.ones(96)
    x[72:] = 0
    assert not e.sign(x)["pass"]
    assert not e.sign(np.r_[np.ones(20), np.zeros(76)])["pass"]
    assert e.sign(np.tile([1] + [0] * 3, 24))["pass"]
    with pytest.raises(ValueError, match="one vote"):
        e.sign(np.ones(384))
    good = {
        "verdict": {
            key + suffix: {
                "specific.positive": True,
                "negative": True,
                "positive": True,
                "specific.negative": True,
            }
            for key in p.PICKS
            for suffix in (".open", ".remove")
        }
    }
    bad = {"verdict": {k: dict(v) for k, v in good["verdict"].items()}}
    bad["verdict"]["joint.remove"]["negative"] = False
    yes = e.decisions([good] * 4)
    no = e.decisions([good] * 3 + [bad])
    held = e.joint({"first": yes, "last": no})
    assert held["joint"] == {"first": True, "last": False, "both": False}
    assert held["first"]["both"]


def test_strict_vocabulary_counts_tie_as_lost_and_recovery_as_a_win():
    base = np.zeros((5, 30))
    target = np.full(5, 34)
    x = np.full(5, 55)
    base[:, 23] = 3
    base[:, 2] = [2, 3.5, 4, 5, 6]

    def run(a):
        top = a[:, 2] > 3
        a[:, 26:] = np.column_stack(
            (
                np.where(top, 34, 55),
                np.where(top, 55, 34),
                np.maximum(a[:, 2], 3),
                np.minimum(a[:, 2], 3),
            )
        )
        return {**order.outcome(a, target, x), "gap": a[:, 2] - 3}

    changed = base.copy()
    changed[:, 2] = [4, 3, 2, 5, 6]
    records = order.summary(
        ["TESTXC"] * 5, {"original": run(base), "protected": run(changed)}
    )["protected"]
    assert [r["n"] for r in records["by_margin"]] == [1] * 5
    assert records["wins"] == 3 and records["rescues"] == 1
    assert records["losses"] == records["lost_with_penultimate"] == 2
    assert records["lost_to_tie"] == 1 and records["events"][1]["winner"] == -1


def test_screen_and_reverse_reject_wrong_fields():
    with pytest.raises(ValueError, match="panel inventory"):
        d.validate({"channels": {}}, 1)
    with pytest.raises(ValueError, match="confirmation frame"):
        d.confirm([], 16)
