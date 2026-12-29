"""A change of winning letter need not mean a nonadditive pair of logits."""

import numpy as np
import pytest

from experiments.cale import corners_plan as plan
from experiments.cale import corners_report as r
from experiments.cale import match_data
from experiments.cale import recombine_plan as p


def example(s=0, additive=False):
    # Four choices c,c,c,b arise even with the strictly additive margins 3,1,1,-1.
    slots = np.tile(np.arange(4).repeat(4), (96, 1))

    def z(margin):
        a = np.full((96, 16, 4, 4), -10.0)
        a[..., s] = margin
        a[..., s ^ 1] = 0
        return a

    baseline = z([3, 3, -1, -1])
    x = {k: baseline for k in plan.ARMS}
    edit = z([3, 1, 1, -1] if additive else [3, 2, 2, -1])
    for name in ("edit", "keep", "rescue", "block.n0", "block.n1", "near"):
        x[name] = edit
    return x, slots, np.ones((96, 8), bool)


@pytest.mark.parametrize("s", [0, 1])
def test_winner_pattern_is_not_evidence_of_nonadditivity(s):
    for additive in (True, False):
        x, slots, late = example(s, additive)
        record, terms = r.analyze(x, slots, s, late)
        assert record["outcomes"]["edit"]["named"]["both_needed"] == 384
        assert record["both_block_keep"] == 384
        assert record["interaction"] == (0 if additive else 2)
        assert record["additive_prediction"]["joint_correct"] == (
            384 if additive else 0
        )
        z = r.statistics(terms, True)
        views = {l: {str(s): {"tests": z}} for l in plan.PANELS}
        assert r.decide(views, s) == {
            "pattern": True,
            "mediated": True,
            "nonadditive": not additive,
        }


def test_correct_endpoints_and_direction_controls_are_required():
    x, slots, late = example()
    x["edit.n0"] = x["edit"].copy()
    record, terms = r.analyze(x, slots, 0, late)
    assert record["both_block_keep"] == 384
    assert not r.statistics(terms, True)["pattern.edit.n0"]["passed"]
    x["edit.n0"] = x["revert"]
    late[24:48] = False
    _, terms = r.analyze(x, slots, 0, late)
    assert not r.statistics(terms, True)["pattern.late_preserved"]["passed"]
    x["edit"][0, 0, 3] = 0
    rec, _ = r.analyze(x, slots, 0, late)
    a = rec["outcomes"]["edit"]
    assert (
        a["native_pair"] == 383
        and a["unclassified"] == 1
        and a["histogram"]["AAA="] == 1
    )


def test_each_of_four_functional_patterns_and_ties_count_once():
    w = np.tile([0, 0, 0, 1], (96, 4, 1))
    w[0] = [[0, 1, 0, 1], [0, 0, 1, 1], [0, 1, 1, 1], [0, 2, 4, 1]]
    out = r.distribution(w, 0)
    assert out["named"] == {
        "both_needed": 380,
        "labels_only": 1,
        "rest_only": 1,
        "either": 1,
    }
    assert out["unclassified"] == 1 and out["histogram"]["AC=B"] == 1


def test_word_order_and_interleaving_are_shared_with_raw_trial_keys():
    x = np.arange(96 * 16 * 2 * 4).reshape(96, 4, 8, 4)
    paired = r.square(x, x + 10000)
    assert paired.shape == (96, 16, 4, 4)
    for k in range(16):
        v = x[0].reshape(32, 4)[k * 2 : k * 2 + 2]
        assert np.array_equal(
            paired[0, k], np.stack([v[0], 10000 + v[0], 10000 + v[1], v[1]])
        )
    assert np.all(r.design("208")[:, :] >= 0)
    assert np.all(r.design("209")[:, :] < 4)
    with pytest.raises(ValueError, match="shape"):
        r.square(x, x[:40])


def test_displacement_norms_and_recovery_must_be_exact():
    a = np.ones((64, 8, 2))
    r.verify_lengths(a)
    a[42, :2, 1] = 2
    with pytest.raises(ValueError, match="late-dependent"):
        r.verify_lengths(a)
    x = np.zeros((96, 4, 8, 4))
    trials = {k: dict.fromkeys(p.KEYS, x) for k in r.MODES}
    r.partition(trials, "fixed")
    for key in ("other", "revert", "rescue"):
        t = trials["aligned-left"]
        k = match_data.key("fixed", key)
        t[k] = x + 0.125
        with pytest.raises(ValueError):
            r.partition(trials, "fixed")
        t[k] = x
