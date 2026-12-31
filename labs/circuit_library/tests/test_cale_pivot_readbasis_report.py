"""Rebuild out-of-panel gaps with explicit indices and verify all outcome counts."""

import json
from math import comb

import numpy as np
import pytest

from experiments.cale import pivot_readbasis_report as q

p = q.p


def test_score_ablation_and_fixed_mean_differ():
    z = np.zeros((len(p.ARMS), 192))
    for k in ("only.p2.1", "mean.p2.1", "project.1", "m63"):
        z[p.ARMS.index(k)] = 2
    r = q.metric(z, np.ones((2, 192)))
    assert "mean" in r["passed"] and "axis" in r["passed"]
    assert r["forward"]["perp.1"]["value"] == 0
    z[p.ARMS.index("meanrot.1")] = 2
    assert "mean" not in q.metric(z, np.ones((2, 192)))["passed"]


def test_failure_is_not_a_rescue_until_gold_returns():
    z = np.zeros((3, 192, 14))
    z[..., 3] = 44
    z[..., 5] = 2
    z[..., 8] = 1
    v = {k: z.copy() for k in p.ARMS}
    for k, token in (("m63", 32), ("drop.p2.1", 55)):
        v[k][0, 2, 3] = token
        v[k][0, 2, 7] = 1
    out = q.behavior(v)
    assert out["aLoss"] == 1 and out["cuts"]["drop.p2"]["remaining"] == 0
    assert not out["cuts"]["drop.p2"]["pass"]
    assert out["cuts"]["rest.p2"]["pass"]


def sign(x, t):
    a = int((x > 0).sum())
    b = int((x < 0).sum())
    prob = sum(comb(a + b, j) for j in range(b + 1)) / 2 ** (a + b)
    assert t["positive"] == a and t["negative"] == b
    assert t["p"] == pytest.approx(prob, abs=0, rel=1e-9)
    assert t["pass"] == bool(
        min(x[:96].sum(), x[96:].sum()) > 0 and prob < 0.025 / 65536
    )


def verify_metric(z, m):
    a, b = z["m48"], z["only.p2.1"]
    h, c = z["m63"], z["rest.p2.1"]
    tests = m["tests"]
    err = lambda k: (z[k] - b) ** 2
    en = (b - a) ** 2
    chk = lambda x: float(1 - x.sum() / en.sum()) if en.sum() else None
    for k, t in m["forward"].items():
        val = chk(err(k))
        if val is None:
            assert t["value"] is None
        else:
            assert t["value"] == pytest.approx(val, abs=1e-9)
    sign(en - 2 * err("mean.p2.1"), tests["mean"]["over"])
    sign(err("meanrot.1") - err("mean.p2.1"), tests["mean"]["rot"])
    sign(en - 2 * err("project.1"), tests["axis"]["over"])
    sign(2 * err("perp.1") - en, tests["axis"]["under"])
    sign(err("perp.1") - err("project.1"), tests["axis"]["lead"])
    for k, name in (("remove.p2.1", "subtract"), ("removeproj.1", "subtractAxis")):
        sign((h - c) ** 2 - 2 * (z[k] - c) ** 2, tests[name]["over"])

    def cost(k, prefix):
        if prefix == "specific":
            return (h - z[f"mean.{k}.1"]) ** 2
        if prefix == "rest":
            return (z[f"rest.{k}.1"] - z["native"]) ** 2
        return (z[f"drop.{k}.1"] - z[f"drop.{k}.0"]) ** 2

    for name in ("specific", "rest", "drop"):
        for k in p.PAIRS:
            if k != "p2":
                sign(cost(k, name) - cost("p2", name), tests[name][k])
    return sum(map(len, tests.values()))


def test_held_out_outcomes():
    f = p.ROOT / "pivot-readbasis.json"
    if not f.exists():
        pytest.skip("requires own checkpoint run")
    doc = json.loads(f.read_bytes())
    y = np.empty((15, len(p.ARMS), 192, 14))
    phi = np.empty((15, 192, 5))
    a = json.loads((p.ROOT / "pivot-781/chain-0.json").read_bytes())["rows"][0]
    for j in range(3):
        shard, sha, disk, geo = q.shard(p.ROOT, j, a)
        assert doc["hashes"][j] == sha and doc["archive"] == disk
        y[:, :, j::3] = shard
        phi[:, j::3] = geo
    count = 0
    for z, t, s in zip(y, doc["rows"], phi, strict=True):
        assert s[:, 1].sum() / s[:, 0].sum() == pytest.approx(t["fraction"])
        for k, m in t["metrics"].items():
            x = (
                z[..., 9] - z[..., 0]
                if k == "A-gold"
                else (z[..., 9, None] - z[..., 10:13]).sum(-1)
            )
            count += verify_metric(dict(zip(p.ARMS, x, strict=True)), m)
    for i, lang in ((0, "ko"), (5, "en"), (10, "ko2")):
        data = doc["joint"][lang]
        v = {k: y[i : i + 3, j] for j, k in enumerate(p.ARMS)}

        def wins(z):
            return z[..., 0] > z[..., 6]

        ok = wins(v["native"])
        high = v["m63"]
        fail = ok & (high[..., 9] > high[..., 6])
        assert fail.sum() == data["choices"]["aLoss"]
        for mode, tests in data["choices"]["tests"].items():
            bits = {}
            for k in p.PAIRS:
                z = v[f"{mode}.{k}.1"]
                recover = fail & wins(z)
                assert (
                    int(recover.sum())
                    == data["choices"]["cuts"][mode + "." + k]["rescued"]
                )
                bits[k] = recover.any(0).astype(int)
            for k, test in tests.items():
                sign(bits["p2"] - bits[k], test)
                count += 1

        def diff(k, v=v):
            z = v[k]
            return z[..., 9] - z[..., 0]

        pred = (
            diff("only.h2.1") + diff("only.h3.1") + diff("rest.p2.1") - 2 * diff("m48")
        )
        for idx, g in enumerate((None, 2, 3, 4, 5, 6)):
            limit = 0 if g is None else diff("native") + g
            truth = (diff("m63") > limit) & ok
            forecast = (pred > limit) & ok
            actual = [
                int(q.sum())
                for q in (truth, truth & forecast, forecast & ~truth, truth & ~forecast)
            ]
            rec = data["additive"]["result"]["separate"]
            assert actual == (rec["raw"] if g is None else rec["adjusted"][idx - 1])
    assert count == doc["tests"] == 1539
