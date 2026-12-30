"""Falsification checks on signed losses and negative controls."""

import numpy as np
import pytest

from experiments.cale import pivot_hazel_data as d
from experiments.cale import pivot_hazel_report as r


def test_identity_null_cannot_pass_even_with_ideal_geometry_and_correct_answers():
    state = {
        "gap": np.ones((96, 2)),
        "T": np.zeros((96, 2), dtype=bool),
        "C": np.ones((96, 2), dtype=bool),
    }
    frame = {
        "native": {"correct": state["C"]},
        "eligibility": {"eligible": True},
        "controls": {
            "core": {
                "input": {"valid": True},
                "remove": {k: {"group": {"matched": True}} for k in r.p.ROTATE},
            }
        },
        "arms": {
            k: {a: [state, state] for a in r.p.arms(k)}
            for k in (r.p.NATIVE, *r.p.SOURCES)
        },
    }
    result = r.study([frame, frame], frame, "core", 1)
    assert r.prev.tally(result) == 150
    assert r.prev.tally(r.study([frame, frame], None, "core", 1)) == 132
    for item in [result["vector"], *result["channels"].values()]:
        assert item["valid"] and not item["selective"]
        assert not any(test["pass"] for test in item["tests"].values())


def test_selectivity_requires_all_matched_comparisons():
    checks = {
        k: {"pass": True}
        for k in (
            "positive",
            "first",
            "matched",
            "up.plus",
            "up.minus",
            "down.plus",
            "down.minus",
        )
    }
    assert r.guard(checks, True) and not r.guard(checks, False)
    for k in checks:
        assert not r.guard({**checks, k: {"pass": False}}, True)


def test_individual_mismatch_is_reported_even_when_group_matches():
    grams = np.tile(np.eye(3), (96, 2, 1, 1))
    grams[0, 1, 2, 2] = 0
    stats = d.scale_stats(grams)
    assert stats["group"]["miss"] == 0
    assert stats["individual"]["zero"] == stats["individual"]["miss"] == 1
    grams[:, :, 1, 1] = 1.20
    assert d.scale_stats(grams)["group"]["miss"] == 6


def test_zero_subtracts_native_loss_and_keep_uses_vector_reference():
    def arms(**items):
        return {k: [{"gap": np.array(v)}] for k, v in items.items()}

    f = {
        "arms": {
            r.p.NATIVE: arms(**{"15": [1, 2], "zeroT1": [1, 0]}),
            "core": arms(
                **{
                    "15": [4, 4],
                    "zeroT1": [3, 2],
                    "value": [2, 1],
                    "keepT1": [2, 3],
                    "dropT1": [2, 4],
                }
            ),
        }
    }
    for k, y in (("zero", [1, 0]), ("keep", [0, 2]), ("drop", [2, 0])):
        assert r.effect(f, "core", 0, k, "T1").tolist() == y


def test_no_unverified_native_or_missing_weight_arms():
    import json

    v = json.loads((r.p.ROOT / "pivot-437/hazel-0.json").read_bytes())["rows"][0]
    d.validate(v, 0)
    v["cross"]["core"].pop("zeroT32")
    with pytest.raises(ValueError, match="coverage"):
        d.validate(v, 0)
