"""Cross-check all raw counterfactuals, ranks, absolute errors and sign tests."""

import json
from itertools import pairwise
from math import comb

import numpy as np
import pytest

from experiments.cale import pivot_readstage_report as r

p = r.p


def test_no_joint_in_predictions_and_second_order_recovery():
    t = {str(i): 3 + (i & 2) + (i & 4) + (i & 8) + int(i & 6 == 6) for i in range(15)}
    assert r.estimate(t, "single") == 17
    assert r.estimate(t, "second") == r.estimate(t, "third") == 18
    assert r.estimate(t, "pair") == 18
    assert r.compare(
        np.array([1, 1, 0, 0], bool), np.array([1, 0, 1, 0], bool), np.ones(4, bool)
    ) == [2, 1, 1, 1]


def test_qualification_requires_every_96_and_24_group():
    y = np.zeros((768, 14))
    y[:, 0] = y[:, 5] = 2
    assert r.eligible(y)["pass"]
    y[-8:, 0] = 1.9
    assert not r.eligible(y)["pass"]
    v = np.ones(768)
    v[-96:] = 0
    assert not r.sign(v)["pass"]
    v[-1] = 1
    assert r.sign(v)["pass"]
    assert r.sign(v)["p"] == 2.0**-673


def test_seeded_block_resampling():
    m = r.draws()
    assert m.shape == (10000, 768) and (m >= 0).all()
    assert (m.reshape(10000, 8, 96).sum(-1) == 96).all()


def read():
    z = np.full((9, len(p.ARMS), 768, 14), np.nan)
    dist = np.full((9, 6, 768, 6), np.nan)
    for j in range(3):
        obj = json.loads((p.ROOT / f"pivot-801/chain-{j}.json").read_bytes())
        for i, row in enumerate(obj["rows"][1:37]):
            b, k = divmod(i, 9)
            col = slice(192 * b + j, 192 * (b + 1), 3)
            z[k, :, col] = row["scores"]
            for a, site in enumerate(p.SITES):
                dist[k, a, col] = row["distances"][site]
    assert np.isfinite(z).all() and np.isfinite(dist).all()
    return z, dist


def check_tail(t, d):
    # The tail denominator can be 2**768, beyond fixed-width NumPy integers.
    k, n = int(np.count_nonzero(d > 0)), int(np.count_nonzero(d))
    prob = sum(comb(n, j) for j in range(n - k + 1)) / 2**n
    assert (t["positive"], t["negative"]) == (k, n - k)
    assert t["p"] == pytest.approx(prob, rel=1e-9, abs=0)
    blocks = d.reshape(8, 96).mean(1)
    np.testing.assert_allclose(blocks, t["means"], atol=1e-10)
    assert t["pass"] == bool(min(blocks) > 0 and prob < 0.025 / 65536)


def test_tail_denominator_for_all_768_nonzero_differences():
    d = np.ones(768)
    doc = r.sign(d)
    assert doc["p"] == 2.0**-768
    check_tail(doc, d)


def formulas(g):
    return {
        "pair": g["7"] + g["9"] - g["1"],
        "heads": g["h2"] + g["h3"] + g["9"] - 2 * g["1"],
        "single": g["3"] + g["5"] + g["9"] - 2 * g["1"],
        "second": g["7"] + g["11"] + g["13"] - g["3"] - g["5"] - g["9"] + g["1"],
        "third": sum(g[str(i)] * (1 if i.bit_count() % 2 else -1) for i in range(15)),
    }


def audit(doc, g):
    t = doc["tests"]
    z = {**g, **{"score." + k: v for k, v in formulas(g).items()}}
    e = {k: (v - z["15"]) ** 2 for k, v in z.items()}
    for k, v in doc["scores"].items():
        assert v["value"] == pytest.approx(1 - e[k].sum() / e["1"].sum(), abs=1e-9)
    for site in r.STAGES:
        for rule in p.RULES:
            key = site + "." + rule
            check_tail(t[key], e["1"] - 2 * e[key])
        for a, b in r.COMPARE:
            check_tail(
                t[site + "." + a + ">" + b], e[site + "." + b] - e[site + "." + a]
            )
    for i, j in pairwise(r.STAGES):
        for k in p.RULES:
            v = e[j + "." + k] - e[i + "." + k]
            check_tail(t[k + "." + i + ">" + j], v)
            check_tail(t[k + "." + j + ">" + i], -v)
    for a, b in r.FACTOR:
        check_tail(t[a + ">" + b], e[b] - e[a])
    check_tail(t["3>rot@7"], (z["rot"] - z["7"]) ** 2 - (z["3"] - z["7"]) ** 2)
    assert sorted(k for k, u in t.items() if u["pass"]) == doc["passed"]
    return len(t)


def outcomes(t, z, dist):
    def best(y):
        return np.where(y[..., 5] > y[..., 6], y[..., 3], -1)

    def gold(y):
        return y[..., 0] > y[..., 6]

    # Top-2 ordering: gold must be strictly higher than the runner-up.
    good = gold(z["native"])
    actual = z["15"]
    yes = best(actual) == 32

    def match(x, y):
        return [np.count_nonzero(good & q) for q in (y, x & y, x & ~y, ~x & y)]

    def count(mask):
        return [np.count_nonzero(mask), np.count_nonzero(mask.sum(0))]

    assert count(good & yes) == t["cases"]
    for key, u in t["factors"].items():
        assert count(good & yes & gold(z[key])) == u["rescued"]
        assert count(good & gold(actual) & ~gold(z[key])) == u["new"]
        assert count(good & (best(z[key]) == 32)) == u["lost"]
    margin = {k: v[..., 9] - v[..., 0] for k, v in z.items()}
    for j, rule in enumerate(p.RULES, 1):
        for i, site in enumerate(r.STAGES):
            u = t["predictions"][rule][site]
            if site == "score":
                pred = formulas(margin)[rule]
                assert match(pred > 0, yes) == u["forecast"]
            else:
                key = site + "." + rule
                pred = margin[key]
                assert match(best(z[key]) == 32, yes) == u["strict"]
                assert count(good & (best(z[key]) != best(actual))) == u["allMismatch"]
                error = dist[:, i, :, j]
                assert (error == 0).sum() == u["hiddenExact"]
                assert error.sum() / dist[:, i, :, 0].sum() == pytest.approx(
                    u["hiddenRatio"], rel=1e-9
                )
                assert (z[key] == actual).all(-1).sum() == u["recordsExact"]
            assert match(pred > 0, margin["15"] > 0) == u["gap"]
            assert np.abs((pred - margin["15"])[good]).mean() == pytest.approx(u["mae"])


def test_raw_reductions_per_site():
    path = p.ROOT / "pivot-readstage.json"
    if not path.exists():
        pytest.skip("requires 801 trajectories")
    doc = json.loads(path.read_bytes())
    data, dist = read()
    n = 0
    for i, lang in enumerate(("ko", "ko2", "en")):
        row = doc["results"][lang]
        z = dict(zip(p.ARMS, data[3 * i : 3 * i + 3].swapaxes(0, 1), strict=True))
        outcomes(row["choices"], z, dist[3 * i : 3 * i + 3])
        for j in range(3):
            metrics = row["cells"][j]["metrics"]
            n += audit(
                metrics["gold"], {k: x[j, :, 9] - x[j, :, 0] for k, x in z.items()}
            )
            n += audit(
                metrics["BCD"],
                {k: 3 * x[j, :, 9] - x[j, :, 10:13].sum(1) for k, x in z.items()},
            )
    assert n == doc["tests"] == 2178
