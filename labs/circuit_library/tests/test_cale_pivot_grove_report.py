"""Reject substitutions in compact scores, controls, transitions and factorial attribution."""

import itertools

import numpy as np
import pytest

from experiments.cale import pivot_grove as p
from experiments.cale import pivot_grove_data as data
from experiments.cale import pivot_grove_report as r


def test_reconstructs_each_of_24_execution_orders_including_interaction():
    x = np.random.default_rng(13).integers(-24, 24, size=(16, 96, 2)) / 8
    sums = {k: np.zeros_like(x[0]) for k in p.BITS}
    for order in itertools.permutations(p.BITS):
        m = 0
        for k in order:
            n = m + p.BITS[k]
            sums[k] += x[n] - x[m]
            m = n
    got = r.permutation_sum(x)
    assert all(np.array_equal(got[k], sums[k]) for k in sums)
    with pytest.raises(ValueError):
        r.permutation_sum(x[:15])


def test_compact_scores_check_ties_first_and_last_for_both_orders():
    labels = np.tile([32, 34, 41], (96, 2, 1))
    a = np.tile([[5, 4, 1, 32, 34, 5, 4], [3, 1, 5, 41, 32, 5, 3]], (96, 1, 1)).astype(
        float
    )
    for first, j in ((True, 1), (False, 0)):
        x = data.decode(a, labels, first)
        assert x["correct"][:, j].all() and not x["correct"][:, 1 - j].any()
        assert (x["gap"] == [1, -2]).all()
    a[0, 0, [1, 6]] = 5
    assert not data.decode(a, labels, False)["correct"][0, 0]
    a[0, 0, 2] = 6
    with pytest.raises(ValueError):
        data.decode(a, labels, True)


def test_route_reordering_is_not_expert_replacement():
    ids = np.tile(np.arange(8), (96, 2, 1))
    weight = (ids + 1) / 36
    rev = ids[..., ::-1].copy()
    rev[:, 0, 0] = 10
    x = data.route((ids, weight), (rev, weight[..., ::-1]))
    assert x["same_set"] == [0, 96] and x["replaced"] == [1.0, 0.0]
    assert np.allclose(x["weight_l1"], [16 / 36, 0.0])


def test_recovered_and_new_errors_are_separate_with_no_double_counting():
    a = np.array([[1, 1, 1, 0, 0]], bool).T
    before = {"T": a, "C": ~a}
    after = {
        "T": np.array([[1, 0, 0, 1, 0]], bool).T,
        "C": np.array([[0, 0, 1, 0, 1]], bool).T,
    }
    assert all(n == [1] for n in r.transitions(before, after).values())


def test_each_control_can_block_the_corresponding_claim():
    positive = {"Y.more": {"pass": True}}
    c = {
        k: {"pass": True}
        for k in ("Y.first", "Y.up.plus", "Y.up.minus", "Y.down.plus", "Y.down.minus")
    }

    def ok(valid=True):
        return list(r.guard(positive, c, "Y", valid).values())

    assert all(ok()) and not any(ok(False))
    c["Y.first"]["pass"] = False
    assert ok() == [True, True, False]
    c["Y.up.plus"]["pass"] = False
    assert ok() == [True, False, False]
    c["Y.down.minus"]["pass"] = False
    assert not any(ok())


def test_letter_order_is_restored_before_attribution(monkeypatch):
    pairs = [["EFGHI" + c for c in ("DB" if i % 2 else "BD")] for i in range(96)]
    monkeypatch.setattr(p, "pairs", lambda: pairs)
    jobs = []
    gram = np.tile(np.eye(3) * 36**2, (64, 1, 1))
    for worker in range(3):
        words = [s for pair in pairs[worker::3] for s in pair]
        targets = np.array([ord(w[-1]) - 33 for w in words])
        letters = np.zeros((64, 26))
        letters[np.arange(64), targets - 32] = 3 + worker
        letters[:, 4] = 2
        top = np.stack([targets, np.full(64, 36)], 1)
        val = np.tile([3 + worker, 2], (64, 1))
        base = {"letters": letters, "top": top, "values": val}
        a = np.hstack([letters[:, [1, 3, 4]], top, val])
        route = {"ids": np.tile(np.arange(8), (64, 1)), "weight": np.ones((64, 8)) / 8}
        row = {
            "scores": dict.fromkeys(p.ARMS, base),
            "routes": dict.fromkeys((p.NATIVE, *p.SOURCES), route),
            "turns": dict.fromkeys(p.LEVELS, gram),
            "projected": dict.fromkeys(p.LEVELS, [36] * 64),
            "removal": {key: dict.fromkeys(p.BLOCKS, gram) for key in p.LEVELS},
            "cross": {key: {m: [a, a] for m in p.arms(key)} for key in p.SOURCES},
        }
        jobs.append([row, row])
    data.validate(jobs[0][0], 0)
    first, last = [data.align(jobs, i) for i in (0, 1)]
    assert not first["native"]["correct"].any() and last["native"]["correct"].all()
    assert (last["native"]["gap"] == np.arange(96)[:, None] % 3 + 3).all()
    result = r.study(last, first, "core", 0)
    assert r.tally(result) == 188 and result["blocks"]["value"]["drop"]["gap"] == [
        0.0,
        0.0,
    ]
    jobs[0][1]["cross"]["36"].pop("4")
    with pytest.raises(ValueError, match="coverage"):
        data.validate(jobs[0][1], 1)
