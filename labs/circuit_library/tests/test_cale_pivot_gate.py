import numpy as np

from experiments.cale import pivot_gate as g


def test_different_questions_and_frozen_inputs():
    a, b = g.p.panels()
    assert len(a) == len(b) == 96
    assert not set(a) & set(b)
    g.p.verify(g.preflight.read(g.p.ROOT / "pivot-inputs.json")["meta"])


def test_gate_requires_each_panel_and_ignored_target():
    z = {k: np.ones((96, 4, 2)) for k in ("native", "other", "target_gap", "gap")}
    z["native"][:, 3, 1] = 0
    assert all(t["pass"] for t in g.grade(z).values())
    z["native"][:8, 0, 1] = 0
    z["gap"][:24, 1, 0] = 0
    z["other"][:17, 3, 1] = 0
    assert [t["pass"] for t in g.grade(z).values()] == [False, False, True, False]
