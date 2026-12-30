"""Adversarial scores for ties, recency of controls and denominator checks."""

import numpy as np

from experiments.cale import pivot_flint_data as d
from experiments.cale import pivot_flint_report as r


def test_strict_decisions_against_outside_vocabulary():
    vals = np.array(
        [
            [[2, 1, 0, 0, 0, 0], [0, 0, 2, 0, 0, 0]],
            [[1, 2, 0, 0, 0, 0], [1, 2, 0, 0, 0, 0]],
            [[2, 1, 0, 0, 0, 0], [2, 1, 0, 0, 0, 0]],
        ]
    )
    top = np.tile([72, 73], (3, 2, 1))
    other = np.array([[[0, -1], [2, -1]], [[0, -1], [3, 3]], [[3, 2], [0, -2]]])
    orig = np.array([[1, 1], [1, 1], [1, 0]], dtype=bool)
    targets = np.array([[33, 35], [33, 35], [72, 35]])
    raw = d.choose(vals, top, other, targets, 0, orig)
    assert raw["C"].tolist() == [[True, False], [False, False], [True, False]]
    assert raw["T"].tolist() == [[False, False], [True, False], [False, False]]
    assert raw["tie"].tolist() == [[False, True], [False, True], [False, False]]
    assert raw["mask"].tolist() == [[1, 68], [2, 64], [64, 1]]


def state(won, gap):
    a = np.full((96, 2), won)
    return {"C": a, "T": ~a, "gap": np.full((96, 2), gap), "mask": np.where(a, 1, 2)}


def test_joint_loss_of_stability_blocks_strong_claim_and_interference():
    yes = state(True, 5)
    no = state(False, -3)
    native = {"clean": yes, "held": no, "live": no}
    mode = "mean.1"
    controls = {mode + "_plus": native, mode + "_minus": native}
    good = {key: yes for key in native}
    changed = {**good, "clean": state(True, 7)}
    last = {
        "native": native,
        "edits": {
            "own": {mode: good, **controls},
            "joint": {mode: changed, **controls},
            "foreign": {mode: native},
        },
    }

    def trial(scope):
        return r.assess(
            last, last, {"passed": {"live": True, "held": True}}, mode, 0, scope, True
        )["paths"]["live"]

    assert trial("own")["strong"]
    assert trial("joint")["pass"] and not trial("joint")["strong"]
    assert r.interference(last, last, 0, mode)["exact"]
    changed["clean"] = state(False, -4)
    assert not trial("joint")["pass"]
    assert not r.interference(last, last, 0, mode)["exact"]
