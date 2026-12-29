"""Do not infer a parameter edit from matching answers alone."""

import numpy as np
import pytest

from experiments.cale import lexical_plan as plan
from experiments.cale import lexical_report as report
from experiments.cale import lexical_rows as r
from experiments.cale import preflight


def design():
    words = np.zeros((16, 94), dtype=int)
    grams = np.zeros((16, 94, 16), dtype=int)
    for i, side in enumerate(plan.source.SIDES):
        for k in plan.source.positions(side)["target"]:
            value = (np.arange(16) >> i) % 2
            words[:, k] = 100 + k * 2 + value
            for j in range(3):
                start = 8 if j == 2 else 0
                grams[:, k + j, start:] = (100 + k + j) * 2 + value[:, None]
    tables = {
        s: {"token": r.derive(words[:8], 1 << i), "ngram": r.derive(grams[:8], 1 << i)}
        for i, s in enumerate(plan.source.SIDES)
    }
    return words, grams, tables


def test_protocol_and_all_positions_including_unchanged_prefix():
    assert plan.RULES == preflight.read(plan.source.ROOT / "lexical-plan.json")
    t, g, maps = design()
    assert r.coverage(t, g, maps) == {
        s: {"token": 32, "ngram": 1280} for s in plan.source.SIDES
    }
    g[8:, 1, 0] = g[0, -40, 1]
    with pytest.raises(ValueError, match="collision"):
        r.coverage(t, g, maps)


def test_an_unseen_or_ambiguous_mapping_must_fail():
    t, g, maps = design()
    t[8, -40] = 909
    with pytest.raises(ValueError, match="missing"):
        r.coverage(t, g, maps)
    t[2, -40] = t[1, -40]
    with pytest.raises(ValueError):
        r.derive(t[:8], 1)


def test_order_independent_row_controls_have_distinct_coordinates_and_preserve_length():
    vec = np.arange(128, dtype=np.float64)
    a, b = [r.direction(vec, "ngram", 723, j) for j in range(2)]
    assert np.array_equal(a, r.direction(vec, "ngram", 723, 0))
    assert not np.array_equal(a, b)
    assert not np.array_equal(a, r.direction(vec, "ngram", 724, 0))
    assert np.array_equal(np.sort(np.abs(a)), vec)


def ideal():
    y = np.broadcast_to(
        ((np.arange(4)[:, None] // 2) ^ (np.arange(8)[None, :] // 4)) * 2, (96, 4, 8)
    ).copy()
    baseline = np.eye(4)[y]
    change = np.eye(4)[y ^ 1]
    z = dict.fromkeys(
        (
            *report.KEYS,
            "peer",
            "other.peer",
            "other.token",
            "other.ngram",
            "other.joint",
        ),
        baseline,
    )
    for key in (
        "joint",
        "token",
        "peer",
        "keep",
        "rescue",
        "near",
        "block.n0",
        "block.n1",
    ):
        z[key] = change
    return z, {"original": y, "swapped": y ^ 1}


def test_actual_replay_and_successful_synthetic_mediation():
    assert len(report.certificate()) == 64
    z, target = ideal()
    row = report.grade(z, target)
    assert len(row["tests"]) == 76 and all(row["decision"].values())
    assert row["original_to_swapped"] == row["block_and_keep"] == 3072
    assert row["arms"]["ngram"]["original"] == 3072


def test_same_winner_but_different_joint_logit_vetoes_the_claim():
    z, gold = ideal()
    z["other.joint"] = z["other.joint"].copy()
    z["other.joint"][0, 0, 0, 3] = 0.01
    row = report.grade(z, gold)
    assert row["joint_drift"]["other.joint"]["changed_winners"] == 0
    assert not row["decision"]["input_supported"]
    assert not row["decision"]["route_supported"]


def test_correct_weight_effect_cannot_rescue_a_failed_path_or_reverse():
    z, gold = ideal()
    z["block"] = z["token"]
    row = report.grade(z, gold)
    assert row["decision"]["input_supported"] and not row["decision"]["path"]
    assert row["block_and_keep"] == 0
    z, gold = ideal()
    z["ngram"] = z["token"]
    assert not report.grade(z, gold)["decision"]["input_supported"]
    z["undo"] = z["token"]
    with pytest.raises(ValueError, match="restoration"):
        report.validate({k: z[k] for k in report.KEYS}, z["base"])
