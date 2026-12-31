"""Known causal factors and independent checks of the permutation averages and tests."""

import json
from itertools import permutations
from math import comb

import numpy as np
import pytest

from experiments.cale import pivot_fjord as p
from experiments.cale import pivot_fjord_report as r


def fixture(i, j):
    # Q alone changes the answer. Gate and keys interact only when both change.
    ids = np.array(
        [ord(x[p.position(i)]) - 33 for pair in p.words(i)[j::3] for x in pair]
    )
    rival = np.array([ord(x) - 33 for pair in p.rival(i)[j::3] for x in pair])

    def scores(value):
        a = np.full(64, value)
        zero = np.zeros(64)
        return np.column_stack(
            [
                a,
                zero,
                np.where(a > 0, ids, rival),
                np.where(a > 0, rival, ids),
                np.maximum(a, zero),
                np.minimum(a, zero),
                a,
                zero,
            ]
        ).tolist()

    effects = dict.fromkeys(p.NAMES, 3.0)
    for m in range(16):
        effects[p.arm(7, m)] = 3 - 4 * (m & 1) - int((m & 6) == 6)
    effects[p.arm(7, "offQ")] = -1
    geo = {}
    for act in p.ACTIONS:
        if act.startswith("omit"):
            for suffix in ("R", "L", "B", "C", "matched"):
                effects[act + suffix] = -2
        g = np.eye(6) * 32
        geo[act] = [{"gram": g, "missing": 0}] * 2
    grid = {k: scores(v) for k, v in effects.items()}
    return {
        "checked": len(grid),
        "live": grid,
        "fixed": grid,
        "geometry": geo,
        "restored": "1" * 64,
    }


def test_query_changes_answer_and_interaction_is_split_equally(monkeypatch):
    jobs = [[fixture(i, j) for i in range(24)] for j in range(3)]
    for j, worker in enumerate(jobs):
        for i, row in enumerate(worker):
            r.verify.validate(row, i, j)
    monkeypatch.setattr(r.verify, "load", lambda _: (jobs, {"spec": p.spec()}))
    doc = r.run()
    for panel in doc["summary"]:
        assert panel["eligible"] == 16
        for read in p.READS:
            v = panel[read]
            assert v["verdict"]["peer"] == {
                "whole": 16,
                "Q": 16,
                "G": 0,
                "K": 0,
                "V": 0,
                "QRows": 16,
                "GRows": 0,
            }
            assert v["recovery"]["7Q"] == {
                "lost": 1536,
                "back": 1536,
                "newLoss": 0,
                "both": 1536,
            }
            for k, m in zip(p.PARTS, (4, 0.5, 0.5, 0), strict=True):
                assert panel["ci"][read + ".7" + k] == pytest.approx([m] * 3)
    jobs[1][1]["live"]["h7_2"][0][2] = jobs[1][1]["live"]["h7_2"][0][3]
    with pytest.raises(ValueError, match="top two"):
        r.verify.validate(jobs[1][1], 1, 1)


def test_large_single_effect_and_peer_ties_cannot_promote_a_factor():
    g = dict.fromkeys(p.NAMES, np.zeros(96))
    g["native"] = np.ones(96)
    g["h6_1"] = np.ones(96)
    for suffix in ("R", "L", "B", "C", "matched"):
        g["putQ" + suffix] = np.ones(96)
    geo = {"within": {"matched": True}, "between": {"matched": True}, "peer": True}
    assert r.contrast(g, "putQ", True, geo)["peer"]["positive"]["passed"]
    g["h6_1"] = np.zeros(96)
    assert not r.contrast(g, "putQ", True, geo)["peer"]["positive"]["passed"]
    assert not r.contrast(g, "putQ", False, geo)["raw"]["positive"]["passed"]


def test_exact_tail_for_96_strict_positive_pairs():
    check_tail(
        np.ones(96),
        {
            "quarters": [24] * 4,
            "positive": 96,
            "negative": 0,
            "p": 2.0**-96,
            "passed": True,
        },
        True,
    )


def check_tail(v, entry, ok):
    m = int(np.count_nonzero(v))
    a = int(np.count_nonzero(v > 0))
    pval = sum(comb(m, j) for j in range(a, m + 1)) / 2**m
    net = np.sign(v).reshape(4, 24).sum(1).tolist()
    assert entry["quarters"] == net
    assert entry["positive"] == a and entry["negative"] == m - a
    assert entry["p"] == pytest.approx(pval, rel=1e-9, abs=0)
    assert entry["passed"] == bool(
        ok and min(net) > 0 and v.mean() > 0 and pval < 0.025 / 524288
    )


def permutation_average(g, h):
    totals = {k: np.zeros(96) for k in p.PARTS}
    for order in permutations("QGKV"):
        m = 0
        for k in order:
            n = m | (1 << "QGKV".index(k))
            totals[k] += g["native" if not m else f"h{h}_{m}"] - g[f"h{h}_{n}"]
            m = n
    return {k: v / 24 for k, v in totals.items()}


@pytest.mark.skipif(
    not (p.ROOT / "pivot-fjord.json").exists(), reason="private outputs"
)
def test_recompute_every_signed_tail_and_paired_interval():
    doc = json.loads((p.ROOT / "pivot-fjord.json").read_bytes())
    jobs, identity = r.verify.load(p.ROOT)
    assert all(doc[k] == v for k, v in identity.items())

    def take(i, z, read, k):
        return np.array([jobs[n % 3][i][read][k][2 * (n // 3) + z] for n in range(96)])

    def ok(y):
        m = y[:, 0] - np.where(y[:, 0] == y[:, 4], y[:, 5], y[:, 4])
        hit = (m.reshape(4, 24) > 0).sum(1)
        return bool(
            hit.sum() >= 80 and hit.min() >= 17 and m.reshape(4, 24).mean(1).min() > 0
        )

    count = 0
    grouped = {}
    for n, row in enumerate(doc["rows"]):
        i, z = divmod(n, 2)
        ready = all(ok(take(j, z, "live", "native")) for j in (i, i ^ 1))
        assert row["eligible"] == ready
        for read in p.READS:
            y = {k: take(i, z, read, k) for k in p.NAMES}
            g = {k: v[:, 0] - v[:, 1] for k, v in y.items()}
            hits = {k: (v[:, 0] == v[:, 4]) & (v[:, 4] > v[:, 5]) for k, v in y.items()}
            for h in p.HEADS:
                for key, phi in permutation_average(g, h).items():
                    grouped.setdefault((row["context"], read, str(h) + key), []).append(
                        phi
                    )
                    assert row[read]["means"][str(h) + key] == pytest.approx(
                        phi.mean(), abs=1e-9
                    )
                    lost = hits["native"] & ~hits[f"h{h}_15"]
                    back = hits[f"h{h}_{15 - (1 << 'QGKV'.index(key))}"]
                    assert (lost & back).sum() == row[read]["recovery"][str(h) + key][
                        "back"
                    ]
            for act in p.ACTIONS:

                def contribution(h, act=act, g=g):
                    if act.startswith("omit"):
                        k = 15 - (1 << "QGKV".index(act[-1]))
                        return g[f"h{h}_{k}"] - g[f"h{h}_15"]
                    k = (
                        15
                        if act == "whole"
                        else act
                        if act.startswith("off")
                        else 1 << "QGKV".index(act[-1])
                    )
                    return g["native"] - g[f"h{h}_{k}"]

                d = contribution(7)
                grouped.setdefault((row["context"], read, act), []).append(d)
                base = g["h7_15" if act.startswith("omit") else "native"]
                geo = row["geometry"][act]
                limit = np.zeros(96)
                enabled = ready
                for bar, extra, valid in [
                    ("raw", [], True),
                    (
                        "within",
                        [g[act + s] - base for s in "RL"],
                        geo["within"]["matched"],
                    ),
                    ("peer", [contribution(6), g[act + "matched"] - base], geo["peer"]),
                    (
                        "active",
                        [g[act + s] - base for s in "BC"],
                        geo["between"]["matched"],
                    ),
                ]:
                    enabled = enabled and valid
                    for x in extra:
                        limit = np.maximum(limit, abs(x))
                    for side, u in (("positive", d), ("negative", -d)):
                        check_tail(
                            u - limit, row[read]["tests"][act][bar][side], enabled
                        )
                        count += 1
    assert count == 8448
    w = r.weights()
    for (c, read, k), lst in grouped.items():
        values = np.array(lst).reshape(2, 8, 96).mean(1).flatten()
        l, m, h = doc["summary"][c]["ci"][read + "." + k]
        assert m == pytest.approx(values.mean(), abs=1e-9)
        assert np.allclose([l, h], np.quantile(w @ values, [0.025, 0.975]), atol=1e-9)
