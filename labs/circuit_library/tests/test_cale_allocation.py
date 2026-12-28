"""Reproducible, nested controls for the matched-allocation experiment."""

import re
from collections import Counter

import numpy as np
import pytest

from experiments.cale import allocation, allocation_audit, geometry, heldout, protocol


def test_questions_are_new_correct_and_position_balanced():
    rows = list(allocation.tasks())
    before = {q["prompt"].split("?")[0] for q in (*protocol.items(), *heldout.tasks())}
    prompts = {q["prompt"].split("?")[0] for q in rows}
    assert len(prompts) == len(rows) == len({q["id"] for q in rows}) == 40
    assert not before.intersection(prompts)
    for row in rows:
        assert row["gold"] in row["options"] and len(set(row["options"])) == 4
        if row["split"] == "math":
            a, b, c, m = map(int, re.findall(r"\d+", row["prompt"]))
            assert str(divmod(a * b + c, m)[1]) == row["gold"]
    for split in ("math", "capital"):
        for rot in (0, 1):
            counts = Counter(
                heldout.choice(r, rot)[1] for r in rows if r["split"] == split
            )
            assert counts == {i: 5 for i in range(4)}


def test_primary_has_all_seeds_and_secondary_has_one_free_seed():
    jobs = list(allocation.jobs())
    assert len(jobs) == len({(m, c) for m, c, _ in jobs}) == 79
    assert sum(g for _, _, g in jobs) == 19
    assert {m for m, c, g in jobs if c == 65 and g} == {"activation"} | {
        f"{group}-{seed}" for seed in allocation.SEEDS for group in allocation.GROUPS
    }
    assert {m for m, c, g in jobs if c == 55 and g} == {"activation"} | {
        f"{group}-101" for group in allocation.GROUPS
    }
    assert allocation.TOTALS == {"free": 760, "choice": 6320, "finished": 79}


def test_shared_random_draws_preserve_the_correct_margins_and_are_nested():
    n = np.array([[0, 1, 2, 4, 8, 8], [1, 3, 4, 6, 7, 8], [1, 0, 0, 0, 1, 2]])
    budgets = {50: np.arange(8) < n[..., None], 65: np.arange(8) < (n // 2)[..., None]}
    seed = 101
    keys = np.random.default_rng(seed).random((3, 6, 8))
    actual = {(c, g): q for c, g, q in allocation.controls(budgets, seed)}
    assert len(actual) == 8
    for cut, group, q in allocation.controls(budgets, seed):
        assert np.array_equal(actual[cut, group], q)
        base = budgets[cut]
        allocation.validate(q, base, group)
        assert not np.any(actual[65, group] & ~actual[50, group])
        if group == "global":
            assert keys[q].min() > keys[~q].max()
        if group == "layer":
            for layer, keep in zip(keys, q, strict=True):
                assert layer[keep].min() > layer[~keep].max()
        if group in ("expert", "shuffled"):
            ranks = geometry.ranks(keys)
            assert np.array_equal(q, ranks < q.sum(axis=2, keepdims=True))
            if group == "shuffled":
                assert not np.array_equal(q.sum(axis=2), base.sum(axis=2))
                with pytest.raises(ValueError, match="expert allocation"):
                    allocation.validate(q, base, "expert")


def test_rejects_equal_global_totals_when_lower_level_budgets_change():
    base = np.array([[[True, True], [False, False]], [[False, False], [False, False]]])
    other = base.copy()
    other[0, 0, 0] = False
    other[1, 0, 1] = True
    allocation.validate(other, base, "global")
    with pytest.raises(ValueError, match="layer"):
        allocation.validate(other, base, "layer")
    other[1, 0, 1] = False
    other[0, 1, 1] = True
    allocation.validate(other, base, "layer")
    with pytest.raises(ValueError, match="histogram"):
        allocation.validate(other, base, "shuffled")
    with pytest.raises(ValueError, match="total"):
        allocation.validate(~base, base, "global")


def test_shuffled_expert_contrast_pairs_the_same_seed_and_question():
    def scores(one, two):
        return {
            "1": {"content": one, "both": False, "strict": False},
            "2": {"content": two, "both": True, "strict": two},
        }

    cases = {
        "65-shuffled-101": scores(False, True),
        "65-shuffled-303": scores(True, False),
        "65-expert-101": scores(True, False),
        "65-expert-303": scores(True, True),
    }
    d = allocation_audit.contrasts(cases, {"math": ["1", "2"]})
    assert d["65/101/expert-shuffled"]["math"]["content"] == {
        "gains": ["1"],
        "losses": ["2"],
    }
    assert d["65/303/expert-shuffled"]["math"]["content"] == {
        "gains": ["2"],
        "losses": [],
    }


def test_choice_only_comparison_never_assigns_zero_free_scores():
    cases = {
        "75-expert-101": {"question": {"both": True}},
        "75-activation": {"question": {"both": True}},
    }
    delta = allocation_audit.contrasts(cases, {"capital": ["question"]})
    assert delta["75/101/activation-expert"]["capital"] == {
        "both": {"gains": [], "losses": []}
    }


def test_calibration_diagnostic_does_not_change_mass_or_overweight_last_layer():
    original = np.array([[[1, 1]], [[12, 6]]])
    raw, balanced = allocation_audit.normalized_scores(original)
    assert raw[1].sum() == pytest.approx(0.9)
    assert balanced.sum(axis=(1, 2)) == pytest.approx([0.5, 0.5])
    assert balanced[1, 0, 0] == pytest.approx(1 / 3)
    assert original.sum() == 20
    with pytest.raises(ValueError, match="invalid calibration"):
        allocation_audit.normalized_scores(np.zeros_like(original))
