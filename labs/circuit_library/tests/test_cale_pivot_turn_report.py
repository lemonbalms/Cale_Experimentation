import json
from copy import deepcopy

import numpy as np
import pytest

from experiments.cale import pivot_turn_report as r


def test_control_uses_every_held_out_recipient_and_no_fillers():
    trial = {
        "dose": [[1.0, 1.0]] * 48 + [[2.0, 1.5]] * 16,
        "reflection": [[1.0, 0.03]] * 48 + [[4.0, 1.5]] * 16,
    }
    jobs = [[deepcopy(trial)] for _ in range(3)]
    assert r.controls(jobs, 0)["violations"] == 0
    jobs[-1][0]["reflection"][47] = [1.0, -0.031]
    assert r.controls(jobs, 0)["violations"] == 1
    jobs[0][0]["dose"][0] = [1.0, 1.031]
    assert r.controls(jobs, 0)["violations"] == 2


def test_larger_denominator_for_control_followup():
    cases = {k: np.ones((72, 2), bool) for k in ("clean", "pair", "other")}
    cases["pair"][:15] = False
    assert r.f.signs(cases, "total")["own"]["pass"]
    assert not r.f.signs(cases, "total", r.p.FAMILY)["own"]["pass"]


def test_repeat_primary_and_check_both_rotations():
    saved = json.loads((r.p.ROOT / "pivot-turn.json").read_text())
    assert r.main() == saved
    _, jobs = r.load(r.p.ROOT)
    first = jobs["positive"][0][0]
    second = jobs["negative"][0][0]
    assert first["scores"]["other"] != second["scores"]["other"]
    assert first["scores"]["pair"] == second["scores"]["pair"]
    bad = deepcopy(second)
    bad["movement"]["pair"] = bad["movement"]["clean"]
    with pytest.raises(ValueError, match="primary"):
        r.check_row(bad, first)
