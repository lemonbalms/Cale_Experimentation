"""Exercise repaired answers and failure gates including dose, specificity and transfer."""

import numpy as np
import pytest

from experiments.cale import pivot_parity as p
from experiments.cale import pivot_parity_report as r


def example():
    means = {
        "native": 4,
        "cut": 1,
        "flip": -1,
        "base": 1,
        "add": 4,
        "negative": -2,
        "cue": -2,
        "order": -1,
        "query": 3,
        "layout": 3,
        "same": 3,
        "borrow": 3,
        "reverse": 0,
        "readCut": 2,
        "readFlip": 0,
        "restFlip": 3,
    }
    out = {}
    for key in ("native", *p.EDIT, *p.MATCH):
        x = np.zeros((96, 8))
        x[:, 0] = means.get(key, 2)
        x[:, 4] = np.maximum(x[:, 0], 0)
        x[:, 5] = np.minimum(x[:, 0], 0)
        out[key] = x
    return out


def test_repair_and_reversal_need_on_item_confirmation():
    y = example()
    matched = {k: {"valid": True} for k in p.MATCH}

    def score(signal=1):
        return r.evaluate(y, np.full(96, signal), matched, True, True)[0]

    assert all(score()["gates"].values())
    assert score()["repairs"]["cue"] == {"lost": 96, "back": 96, "newLoss": 0}
    assert not score(-1)["gates"]["strong"]
    for control in p.MATCH:
        matched[control]["valid"] = False
        assert not score()["gates"]["path"]
        matched[control]["valid"] = True
    for name in ("readFlip", "borrow", "same", "add", "turn"):
        orig = y[name]
        y[name] = y["native"] if name == "readFlip" else y["flip"]
        assert not score()["gates"]["path"], name
        y[name] = orig
    y["cue"][:11] = y["native"][:11]
    y["query"][:14] = y["flip"][:14]
    assert score()["repairs"]["cue"] == {"lost": 85, "back": 82, "newLoss": 11}


def test_all_26_competitors_and_ties():
    y = np.zeros((96, 2, 26))
    y[:, :, 0] = 1
    y[:, 1, 1] = -1
    y[0, 1, 25] = 1
    y[1, 1, 22] = -1
    y[2, 0, 8] = 1
    v, d = r.direct(y, np.zeros(96, int), np.ones(96, int))
    assert v == {"native": 95, "best": 95, "worst": 95, "pair": 94}
    assert (d == 2).all()


def test_question_only_or_reversed_sign_corruption_fails():
    a = np.zeros((64, 2, 26))
    b = a.copy()
    a[:, 0, 3] = 2
    r.verify.verify_corners(a, b)
    a[0, 0, 3] = 3
    with pytest.raises(ValueError, match="two-factor signs"):
        r.verify.verify_corners(a, b)
    a[0, 1, 3], a[1, 1, 3] = 0.25, -0.25
    b[:, 1] = -a[:, 1]
    r.verify.verify_corners(a, b)
    b[1, 1, 3] = 0
    with pytest.raises(ValueError, match="two-factor signs"):
        r.verify.verify_corners(a, b)
