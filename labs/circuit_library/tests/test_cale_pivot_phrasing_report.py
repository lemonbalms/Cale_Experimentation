"""Known interventions, false word attribution, invalid donors and tie handling."""

from itertools import product

import numpy as np
import pytest

from experiments.cale import pivot_phrasing_report as r

p = r.p


def test_separate_and_complementary_arms_recover_an_additive_value_source():
    weights = {34: 1, 38: 2, 58: 5, 61: 9, 59: 4, 60: 1, 40: 2}
    f = {}
    for q, g, k, v in p.CORNERS:
        val = sum(weights.get(t, 0) for t in p.SITES[v])
        f[p.arm(q, g, k, v)] = np.full(96, (1 - q) * val * (1 if k != "none" else -1))
    a, b = r.local(f)
    assert (a["total"] == 48).all() and (a["opposite"] == 48).all()
    assert (b["jointBack.active"] == 44).all() and (b["jointBack.border"] == 38).all()
    for change in ("put.", "back."):
        assert (a[change + "late"] == 28).all()
        assert (a[change + "lead"] == -8).all()
        assert (a[change + "excess34"] == 22).all()
    assert (a["border"] == 16).all()
    assert r.assess(f, True, None, True)[0]["gates"]["dominant"]
    assert not r.assess(f, False, None, True)[0]["gates"]["late"]


def test_shapley_is_conditional_and_d_only_is_a_different_intervention():
    y = {k: np.full(96, 10.0) for k in p.NAMES}
    y["base.M"] += 3
    y["base.D"] -= 5
    y["base.MD"] -= 1
    y[r.ID["swap"]] -= 6
    y[r.ID["back_late"]] -= 3
    y["only_back_late"] -= 4
    y["flip"] -= 2
    d, e = r.downstream(y)
    assert (d["D"] == 4.5).all() and (e["base.M"] == -3.5).all()
    assert (d["offset"] == 1.25).all()
    assert (d["back.late.viaD"] == 2).all()
    assert (d["back.late.viaRest"] == 1).all()
    row, _ = r.assess(y, True, {"matchL": {"valid": False}, "matchQ": {"valid": True}})
    assert not row["tests"]["overL"]["positive"]["passed"]
    assert row["tests"]["overQ"]["positive"]["passed"]


def test_lost_ties_and_unique_switches_use_same_input_overlap():
    a = np.array([[6, 5, 12, 13, 6, 5], [7, 2, 12, 14, 7, 4], [5, 2, 12, 13, 5, 4.5]])
    y = {k: a.copy() for k in p.NAMES}
    x = y[r.ID["swap"]]
    x[0] = [4, 5, 13, 12, 5, 4]
    x[1] = [4, 2, 14, 12, 4, 4]
    y[r.ID["back_late"]][0] = x[0]
    y[r.ID["back_assistant"]][1] = x[1]
    s, _ = r.choices(y, np.array([13, 13, 13]))
    assert s["strata"]["swap.1.1"]["runnerWon"] == 1
    assert s["strata"]["swap.0.0"]["targetTied"] == 1
    assert s["overlap"]["both"] == 0
    assert s["overlap"]["only61"] == s["overlap"]["pairOnly"] == 1


def test_lexical_test_requires_both_backgrounds_and_the_full_cohort():
    g = {}
    for b, w, z in product(range(2), range(16), range(2)):
        row = {"valid": True, "dose": {"matchL": {"valid": True}}}
        code = 1.0 if p.MASKS[w] & 1 else 0.0
        data = {k: np.full(96, code) for k in p.ENDPOINT}
        g[b, 0, w, 0, z] = (row, {"live": data})
    d = r.core.draws(p)
    for a, v in ((0, 2), (3, 1)):
        assert r.wording(g, 0, 0, a, v, d)["counts"]["lead"] == [2, 0]
    g[1, 0, 3, 0, 0][0]["valid"] = False
    assert r.wording(g, 0, 0, 3, 1, d)["counts"]["lead"] == [1, 0]
    g[0, 0, 0, 0, 0][0]["dose"]["matchL"]["valid"] = False
    assert r.wording(g, 0, 0, 0, 2, d)["counts"]["overL"] == [1, 0]
    doc = {
        "spec": {"block": 0, "pairs": "identical"},
        "axes": 1,
        "projection": 2,
        "packs": 3,
        "ranking": 4,
        "factors": 5,
        "hashes": {"h": "1"},
    }
    with pytest.raises(ValueError, match="ordered shards"):
        r.verify.sealed([doc] * 4)


def simulated_report(monkeypatch):
    from types import SimpleNamespace

    rng = np.random.default_rng(694)
    jobs = []
    for j in range(3):
        y = {k: np.tile([4, 3, 33, 34, 4, 3, 0, 0], (64, 1)) for k in p.NAMES}
        for k in p.NAMES[1:]:
            y[k][:, 1] -= rng.integers(0, 4, size=64)
        post = rng.normal(size=(len(p.CORNERS), 64))
        one = {
            "live": y,
            "fixed": y,
            "dose": {k: np.ones((64, 3)) for k in ("matchQ", "matchL")},
            "post": post,
        }
        signals = np.zeros((8, 64, 26))
        signals[:, :, 1] = [1, -1] * 32
        signals[:, :, 2] = -signals[:, :, 1]
        signals[1] *= -1
        signals[2] = 0
        jobs.append([dict(one, signals=signals), dict(one, signals=-signals)])
    part = SimpleNamespace(
        indices=lambda i: (0, 0, 0, 0),
        rival=lambda i: [("C", "C")] * 96,
        words=lambda i: [("B", "C")] * 96,
    )
    row, data = r.cell(jobs, part, 0, 0, [[{"ok": True}] * 2] * 2)
    row["code"] = r.coding.quartet(jobs, part, 0)
    grid = {
        (b, c, w, q, z): (
            dict(row, block=b, context=c, word=w, cue=q, placement=z),
            data,
        )
        for b, c, w, q, z in product(range(2), range(3), range(16), range(2), range(2))
    }
    docs = [
        {
            "spec": {"block": j, "pairs": "same"},
            "axes": 1,
            "projection": 2,
            "packs": 3,
            "ranking": 4,
            "factors": 5,
            "hashes": {i: 6 * j + i for i in range(6)},
        }
        for j in range(4)
    ]
    monkeypatch.setattr(p, "DRAWS", 12)
    return r.report(docs, grid)


def test_all_report_addresses_are_used_and_simulated_scores_serialize(monkeypatch):
    import json

    result = simulated_report(monkeypatch)
    assert result["tails"] == 135144 and len(result["lexical"]) == 14
    assert len(result["panels"][0]["edges"][1]) == 15
    code = result["panels"][0]["code"][0]
    assert code["base"]["correct"] == 192 and code["base"]["d"] == 2.0
    assert code["swap"]["reverse"] == 192 and code["back_late"]["recovered"] == 192
    assert code["put_user"]["correct"] == code["put_user"]["reverse"] == 0
    assert json.dumps(result["panels"], allow_nan=False)
