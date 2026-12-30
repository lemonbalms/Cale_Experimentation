import numpy as np

from experiments.cale import pivot_injection_boundary_report as b
from experiments.cale import pivot_injection_report as r


def test_vector_plus_sigmoid_and_shared_plus_gains_in_both_orders():
    scores = dict(zip(r.p.PATHS, (3, 4, 9, 11, 13, 10), strict=True))
    d = r.contrasts(scores)
    assert d["shared.alone.up"] == 7 and d["shared.after.up"] == 4
    assert d["gain.alone.up"] == 5 and d["gain.after.up"] == 2
    assert d["interaction.up"] == -3
    assert d["vector.up"] == 6 and d["sigmoid.up"] == 1
    assert d["vector_over_sigmoid.up"] == 5
    assert d["shared_and_gain.up"] == 9
    assert len(d) * 4 == r.COUNT


def test_predeclared_amplification_gate_cannot_be_bypassed():
    data = {
        i: {"scores": np.zeros((96, 17, 4, 4)), "wins": np.zeros((96, 17, 4, 4), int)}
        for i in (1, 2, 3)
    }
    t, _ = r.base.terms(data, study=r.p, effects=r.contrasts, count=r.COUNT)
    tests = {k: {"pass": True} for k in t}
    assert r.verdict(True, tests)["shared_larger.margin"]
    tests["amplification.adjusted.margin"]["pass"] = False
    v = r.verdict(True, tests)
    assert v["live.margin"] and v["fixed.margin"]
    assert not v["shared_larger.margin"] and not v["shared.up.margin"]
    assert v["shared.up.wins"]


def test_boundary_uses_abcd_as_last_stratum_and_respects_win_units():
    x = np.repeat([1, 2, 3, -1], 24)

    def cols(v):
        return {"live": v, "fixed": np.zeros(96), "routed": 0.5 * v}

    t = b.terms(
        {
            key: {"target": cols(x), "control": cols(0.5 * x)}
            for key in ("margin", "wins")
        }
    )
    assert (t["amplification.mean.adjusted.margin"][0] == 1.5).all()
    assert (t["amplification.mean.adjusted.wins"][0] == 108).all()
    assert (t["shared_and_gain.WXYZ.raw.margin"][0] == 1).all()
    assert len(t) == 32
    assert b.lab_plan.digest(b.plan.BOUNDARY) == b.PREDICTION
