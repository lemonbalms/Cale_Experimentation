"""Separate relative superiority from exact and loss-bounded score recovery."""

import numpy as np
import pytest

from experiments.cale import trio_plan as p
from experiments.cale import trio_report as r


def test_joint_win_is_separate_from_projection_dominance_and_preservation():
    y = np.array([[ord(c) - 65 for c in pair] for pair in p.PAIRS] * 16)
    z = {k: np.zeros((96, 4)) for k in p.ARMS}
    ix = np.arange(96)
    for k in (
        "l",
        "cut.triple",
        "cut.proj.b",
        "cut.proj.v",
        "cut.proj.bbb",
        "cut.proj.vvv",
    ):
        z[k][ix, y[:, 0]] = 4
    for k in (
        "u1",
        "pass.triple",
        "pass.proj.b",
        "pass.proj.v",
        "pass.proj.bbb",
        "pass.proj.vvv",
    ):
        z[k][ix, y[:, 1]] = 4
    z["pass.proj.v"][ix[:8], y[:8, 1]] = 3
    z["pass.proj.v"][ix[8:20], y[8:20, 1]] = 2.99
    z["pass.proj.v"][20] = 0
    z["cut.triple"][0] = 0
    terms, markers, agreement = r.contrasts(z, y)
    assert 2 * len(terms) + 16 <= p.FAMILY
    assert markers["all"]["strict"] == 95 and markers["all"]["pair.both"] == 83
    assert agreement["pair.pass"]["lost_win"] == 1
    assert agreement["pair.pass"]["exact"] == 75
    assert (terms["dominance.pass.choice"][0] > 0).sum() == 95
    assert terms["preserve.triple"][0].sum() == 96
    assert terms["coverage.strict"][1] == 0.6 and terms["preserve.pair"][1] == 0.8


def test_equal_scores_are_required_for_all_undo_and_full_transfer_checks():
    scores = {k: [0, 0, 0, 1] for k in p.ARMS}
    row = {"prefix": [0] * 4, "scores": scores}
    r.data.replay(row, row)
    for k in ("second.undo.l", "cut.proj.b", "pass.proj.bbb", "second.pass.proj.undo"):
        with pytest.raises(ValueError, match="undo|projection/state"):
            r.data.replay(row | {"scores": scores | {k: [1, 0, 0, 1]}}, row)
