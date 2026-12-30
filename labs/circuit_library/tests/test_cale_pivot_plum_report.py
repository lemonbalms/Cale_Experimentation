"""Counterexamples for frozen rivals and the serial and factorial decompositions."""

import numpy as np
import pytest

from experiments.cale import pivot_plum_report as r


def test_frozen_error_excludes_the_target_even_if_the_prediction_is_wrong():
    row = np.array(
        [[7, 1, 6, 0, 3, 32, 34, 7, 6, 1], [1, 7, 6, 0, 2, 33, 34, 7, 6, 7]], float
    )
    m = r.data.metrics(row, np.array([32, 32]), "A")
    assert m.tolist() == [[1, 6, 1, 1], [-5, -6, -6, 0]]
    row[0, 9] = 8
    with pytest.raises(ValueError, match="competitor"):
        r.data.metrics(row, np.array([32, 32]), "A")


def test_modified_frozen_id_or_score_fails():
    x = [3, 1, 5, 0, 2, 34, 32, 5, 3]

    def scores(k):
        return [x + [k] for _ in range(64)]

    obj = {"scores": {"host": scores(5), "alt": scores(5)}, "controls": {}}
    row = {"native": [x] * 64, "rival": [34] * 64, "routes": {"one": obj}}
    first = np.full(64, 36)
    truth = np.full(64, 32)
    r.data.check_values(row, first, truth)
    row["rival"][0] = 32
    with pytest.raises(ValueError, match="rival"):
        r.data.check_values(row, first, truth)
    row["rival"][0] = 34
    obj["scores"]["alt"][10][-1] = 4
    with pytest.raises(ValueError, match="competitor"):
        r.data.check_values(row, first, truth)


def test_boolean_expansion_recovers_positive_pair_and_negative_four_way_term():
    effects = {
        f"m{i}": i.bit_count() + 2 * ((i & 3) == 3) - 3 * (i == 15)
        for i in range(1, 16)
    }
    assert r.partition(effects) == {"order1": 4, "order2": 2, "order3": 0, "order4": -3}


def test_interaction_is_removed_at_only_the_first_nonlinearity_and_control_matters():
    def get(source, k, s=None):
        key = k if source == "scores" else k if k in r.p.PATHS else "m15"
        val = 0
        if key in r.p.MASKS:
            mask = int(key[1:])
            val = -mask.bit_count() - 2 * ((mask & 3) == 3)
        elif key in r.p.CUTS:
            val = -6 if key == "low" else -4
        return np.full((96, 4), val, dtype=float)

    ctx = {
        "baseline": {"eligible": True},
        "controls": {k: {"matched": True} for k in r.data.EDGES},
    }
    doc, series = r.measure(get, ctx)
    assert r.tally(doc) == 832
    assert (series["excess.fixed"] == 2).all() and (
        series["remainder.fixed"] == 0
    ).all()
    positive = {
        k for k, rec in doc["comparisons"].items() if rec["fixed"]["verdict"]["pos"]
    }
    assert {"excess", "step.silu", "silu"} <= positive
    assert not {"low", "step.pre", "step.gate"} & positive
    ctx["controls"]["m8"]["matched"] = False
    doc, _ = r.measure(get, ctx)
    assert not doc["comparisons"]["excess"]["fixed"]["valid"]
    assert doc["comparisons"]["m15"]["fixed"]["verdict"]["pos"]


def test_profile_uses_pooled_squares_and_handles_zero_change():
    table = np.zeros((96, 11, 3))
    table[0, -1] = [2, 1, 0.25]
    x = {
        mode: {name: table for name in stages} for mode, stages in r.data.LEVELS.items()
    }
    v = r.profile([x] * 4)["actual"]["low"]
    assert v["15"]["ratio"] == 0.5
    assert v["3"]["ratio"] is None
    assert np.isclose(v["15"]["round"], 0.25 / np.sqrt(96))
