import numpy as np
import pytest

from experiments.cale import pivot_hyssop as p
from experiments.cale import pivot_hyssop_report as report


def test_matching_fails_for_missing_controls_poor_coverage_and_unmatched_shards():
    lengths = np.ones((3, 32, 3))
    assert report.length_gate(lengths)["matched"]
    lengths[0, 0] = 0
    assert report.length_gate(lengths)["matched"]
    lengths[1, 0, 1] = 0
    assert not report.length_gate(lengths)["matched"]
    lengths[:] = 1
    lengths[1, :4, 2] = 0.9
    assert report.length_gate(lengths)["matched"]
    lengths[2, 0, 2] = 0.9
    assert not report.length_gate(lengths)["matched"]
    lengths[:] = 1
    lengths[1, 0, 2] = 3
    assert not report.length_gate(lengths)["matched"]


def example():
    keys = list(p.PAIRS) + list(p.COMBOS)
    votes = {
        f"{z}_{family}.{op}.{field}": -1
        for op in keys
        for field in p.FIELDS
        for z in "01"
        for family in p.FAMILIES
    }
    for z in "01":
        for op in p.MATCH:
            for field in p.FIELDS:
                votes[f"{z}_length_{op}.{op}14.{field}"] = -1
    means = {k: [-1.0] for k in keys}
    return votes, [{"means": means}]


def test_no_rescue_by_pooled_means_or_directional_controls():
    w, r = example()
    assert "14" in report.decide(w, r)["covered"]
    r[0]["means"]["dNeed14"] = [-0.84]
    d = report.decide(w, r)
    assert "14" not in d["covered"] and "14" in d["majority"]
    w["1_length_pNeed.pNeed14.gap"] = 0
    assert "14" not in report.decide(w, r)["gap"]
    r[0]["means"]["putcarry"] = [-0.49]
    assert "carry" not in report.decide(w, r)["strong"]
    del w["1_length_pNeed.pNeed14.gap"]
    with pytest.raises((ValueError, RuntimeError, AssertionError), match="coverage"):
        report.decide(w, r)


def test_only_both_contexts_below_threshold_support_small_mean_interaction():
    w, r = example()
    for op in p.COMBOS:
        r[0]["means"][op] = [-0.01]
    assert report.decide(w, r)["small"] == ["14", "23"]
    r[0]["means"]["pHigh14"] = [0.11]
    assert report.decide(w, r)["small"] == ["23"]
