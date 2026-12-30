"""Validate nonlinear interactions and paired-support gates under exact nulls."""

import json

import numpy as np
import pytest

from experiments.cale import pivot_willow_report as r

p = r.p


def test_frozen_sign_reader_never_calls_zero_a_letter():
    values = np.array(
        [[[1, -1, 1, -1], [1, 1, 1, 1]], [[0, 0, 0, 0], [-1, 2, -0.2, -0.4]]]
    )
    signs = r.signs(values)
    assert signs["correct"] == [1, 2] and signs["zero"] == [1, 0]
    assert signs["product_correct"] == [1, 1] and signs["gate_positive"] == [1, 1]


def synthetic():
    state = {
        "gap": np.ones((96, 2)),
        "lead": np.ones((96, 2)),
        "C": np.ones((96, 2), bool),
        "T": np.zeros((96, 2), bool),
    }
    return {
        "native": {"correct": state["C"]},
        "eligibility": {"eligible": True},
        "controls": {
            k: {
                "input": {"valid": True},
                "remove": {q: {"group": {"matched": True}} for q in p.ROTATE},
            }
            for k in p.LEVELS
        },
        "arms": {
            k: {
                a: [{n: v.copy() for n, v in state.items()} for _ in p.PATHS]
                for a in p.arms(k)
            }
            for k in (p.NATIVE, *p.SOURCES)
        },
        "responses": {
            k: {m: np.ones((96, 2, 4)) for m in ("original", *p.MODES)}
            for k in (p.NATIVE, *p.LEVELS)
        },
    }


def test_identity_null_yields_no_candidate_at_any_endpoint(monkeypatch):
    f = synthetic()
    monkeypatch.setattr(
        r.d, "load", lambda root: ([], {"edits": {"valid": [True, True]}})
    )
    monkeypatch.setattr(r.d, "align", lambda jobs, i: f)
    result = r.main()
    assert result["count"] == 12448
    for item in result["frames"].values():
        for path in p.PATHS:
            assert all(
                not g["positive"] for g in item["core"][path]["weights"].values()
            )
            assert all(
                not g["selective"] for g in item["core"][path]["groups"].values()
            )
    json.dumps(result, allow_nan=False)


def test_margin_support_uses_original_wins_and_its_cutoff_is_inclusive():
    x = synthetic()
    g = x["arms"]["core"]["15"][-1]["gap"]
    g[:, 1] = 2
    g[:24, 1] = 1.25
    assert r.margins(x, "core")["matched"]["enough"]
    x["native"]["correct"][0, 1] = False
    z = r.margins(x, "core")
    assert not z["matched"]["enough"] and z["matched"]["count"] == 23
    g[:, 1] = 2
    z = r.margins(x, "core")
    assert z["matched"]["before"] is None and z["matched"]["count"] == 0


def test_interaction_is_the_change_of_either_simple_effect():
    result = r.interaction(4, 10, 5, 14)
    assert result["interaction"] == 3
    assert result["interaction"] == result["first_given_second"] - result["first"]
    assert result["interaction"] == result["second_given_first"] - result["second"]


def test_weight_nulls_require_post_rounding_geometry():
    gram = np.tile(np.eye(4), (2, 1, 1))
    assert r.d.geometry(gram)["valid"] == [True, True]
    gram[1, 1, 2] = gram[1, 2, 1] = 0.1
    gram[0, 2, 2] = 1.11
    assert r.d.geometry(gram)["valid"] == [False, False]
    gram[0, 2, 2] = -1
    with pytest.raises(ValueError):
        r.d.geometry(gram)
