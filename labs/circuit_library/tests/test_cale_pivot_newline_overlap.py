"""Deliberately give the paired and singleton interventions disjoint successes."""

import numpy as np
import pytest

from experiments.cale import pivot_newline_overlap as audit


def example():
    y = {k: np.ones((4, 8)) for k in audit.p.NAMES}
    for v in y.values():
        v[:, 5] = 0
    y["h7q1g0-all-all"][:, 0] = 0
    y["h7q1g0-all-no_late"][:2, 0] = 0
    y["h7q1g0-all-no_assistant"][2:, 0] = 0
    return y


def test_equal_rescue_totals_can_have_no_shared_cases():
    m = audit.masks(example())
    assert m["late"].sum() == m["assistant"].sum() == 2
    assert m["onlyPair"].sum() == m["only61"].sum() == 2
    assert not m["common"].any()


def test_matched_operator_outcomes_use_the_same_restored_questions():
    y = example()
    op = {k: y.get(k, y["native"]).copy() for k in audit.w.NAMES}
    op["cut-0-none-none"][2, 0] = 0
    m = audit.masks(y, op)
    assert m["cut.failNative"].sum() == m["cut.neverLost"].sum() == 1
    assert m["restore.rescued"].sum() == 2
    op["native"][1, 4] = 0
    with pytest.raises(ValueError, match="unpaired"):
        audit.masks(y, op)


@pytest.mark.skipif(
    not (audit.p.ROOT / "pivot-newline.json").exists(), reason="private scores"
)
def test_trace_bound_overlap():
    result = audit.run(operators=(audit.p.ROOT / "pivot-alphabet.json").exists())
    a, b, c = result["panels"]
    assert (
        max(a["stems"], c["stems"])
        <= result["distinctUnequalLossStems"]
        <= a["stems"] + c["stems"]
    )
    assert b["items"]["lost"] == sum(b["lossLayout"].values())
