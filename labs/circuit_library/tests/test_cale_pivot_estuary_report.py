"""Known effects, false-positive guards and an independent audit from the worker rows."""

import json
from math import comb

import numpy as np
import pytest

from experiments.cale import pivot_estuary as p
from experiments.cale import pivot_estuary_report as r


def synthetic(i, j):
    q = p.position(i)
    ids = np.array([ord(x[q]) - 33 for pair in p.words(i)[j::3] for x in pair])
    rivals = np.array([ord(x) - 33 for pair in p.rival(i)[j::3] for x in pair])

    def scores(g):
        a = np.full(64, g)
        zero = np.zeros(64)
        return np.column_stack(
            (
                a,
                zero,
                np.where(a > 0, ids, rivals),
                np.where(a > 0, rivals, ids),
                np.maximum(a, zero),
                np.minimum(a, zero),
                a,
                zero,
            )
        ).tolist()

    d = {"native": 3}
    geo = {}
    if i < p.HOLDOUT:
        d = dict.fromkeys(p.NAMES, 1)
        d.update(native=3, mid=1, flip=-1, plus=4, cut=3, minus=2, all=-1, omit=3)
        a, b, c, e = np.eye(4)
        for key in p.SOURCES:
            sign = {"home": 1, "same": 1, "reversed": -1, "novel": 0, "novelRev": 0}[
                key
            ]
            d[key + "P"] = d[key + "BP"] = 1 + 2 * sign
            d[key + "N"] = d[key + "BN"] = 1 - 2 * sign
            t = a if sign >= 0 else -a
            vectors = np.stack([a, t, -t, b, -b, c, -c, e, -e])
            geo[key] = [32 * vectors @ vectors.T] * 2
    table = {k: scores(v) for k, v in d.items()}
    return {
        "checked": len(table),
        "live": table,
        "fixed": table,
        "geometry": geo,
        "restored": "e" * 64,
    }


def test_both_blocks_content_and_cue_separate_and_donor_eligibility(monkeypatch):
    jobs = [[synthetic(i, j) for i in range(p.CELLS)] for j in range(3)]
    for j, worker in enumerate(jobs):
        for i, row in enumerate(worker):
            r.verify.validate(row, i, j)
    monkeypatch.setattr(r.verify, "load", lambda _: (jobs, {"spec": p.spec()}))
    doc = r.run()
    for panel in doc["summary"]:
        assert panel["ci"]["live.identity"] == pytest.approx([4] * 3)
        assert panel["ci"]["live.interaction"] == pytest.approx([1] * 3)
        assert panel["ci"]["mlp.erase"] == pytest.approx([0] * 3)
        for read in p.READS:
            data = panel[read]
            assert data["verdict"]["peer"] == {
                "ordered": 16,
                "restored": 16,
                "necessary": 0,
                "signedAlone": 16,
                "content": 16,
                "generalCue": 0,
            }
            assert not any(data["verdict"]["active"].values())
            assert data["recovery"]["omit"] == {
                "lost": 1536,
                "back": 1536,
                "newLoss": 0,
            }
            assert data["recovery"]["reversedP"]["back"] == 0
    doc["originals"][2 * (p.donor(0) ^ 1)]["ok"] = False
    row, _ = r.cell(jobs, 0, 0, doc["originals"])
    assert row["ready"] == {
        "home": True,
        "same": False,
        "reversed": True,
        "novel": True,
        "novelRev": True,
    }
    assert row["live"]["verdict"]["peer"]["ordered"]
    assert not row["live"]["verdict"]["peer"]["content"]
    geo = jobs[0][0]["geometry"]
    geo["same"] = [np.eye(9)] * 2
    assert not r.verify.geometry([job[0] for job in jobs], 0)["same"]["matched"]
    geo["same"] = [-np.eye(9)] * 2
    with pytest.raises(ValueError, match="geometry"):
        r.verify.validate(jobs[0][0], 0, 0)


def test_pure_cue_survives_placement_and_novel_letters_but_peer_tie_blocks():
    g = dict.fromkeys(p.NAMES, np.zeros(96))
    for key in p.SOURCES:
        g[key + "P"] = np.ones(96)
        g[key + "N"] = -np.ones(96)
    ready = dict.fromkeys(p.SOURCES, True)
    geo = {key_0: {"matched": True} for key_0 in p.SOURCES}

    def verdict():
        trials = {k: r.comparison(g, k, ready, geo) for k in p.CONTRASTS}
        return r.decision(trials, "peer")

    assert verdict()["generalCue"] and not verdict()["content"]
    g["novelRev6P"], g["novelRev6N"] = g["novelRevP"], g["novelRevN"]
    assert not verdict()["generalCue"]


def independent(g):
    d = {k: g[k + "P"] - g[k + "N"] for k in p.SOURCES}
    d.update(
        identity=(d["same"] - d["reversed"]) / 2,
        novelOrder=(d["novel"] - d["novelRev"]) / 2,
    )
    d.update(
        erase=g["native"] - g["mid"],
        reverse=g["mid"] - g["flip"],
        bare=g["plus"] - g["cut"],
        mask=g["native"] - g["cut"],
        common=g["mid"] - g["cut"],
        reinsert=g["omit"] - g["all"],
    )
    return d


def test_exact_tail_for_96_strict_positive_pairs():
    audit_tail(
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


def audit_tail(x, rec, valid):
    a = (x > 0).sum().item()
    n = int(np.count_nonzero(x))
    net = np.sign(x.reshape(4, -1)).sum(1).tolist()
    tail = sum(comb(n, k) for k in range(a, n + 1)) / (2**n)
    assert rec["positive"] == a and rec["negative"] == n - a and rec["quarters"] == net
    assert rec["p"] == pytest.approx(tail, rel=1e-9, abs=0)
    assert rec["passed"] == bool(
        valid and min(net) > 0 and x.mean() > 0 and tail < 0.025 / 524288
    )


@pytest.mark.skipif(
    not (p.ROOT / "pivot-estuary.json").exists(), reason="private outputs"
)
def test_all_contrasts_from_native_scores_and_paired_bootstrap():
    jobs, identity = r.verify.load(p.ROOT)
    doc = json.loads((p.ROOT / "pivot-estuary.json").read_bytes())
    assert all(doc[k] == v for k, v in identity.items())

    def result(i, z, read, k):
        return np.array([jobs[n % 3][i][read][k][2 * (n // 3) + z] for n in range(96)])

    ok = []
    for i in range(56):
        for z in (0, 1):
            y = result(i, z, "live", "native")
            m = y[:, 0] - np.where(y[:, 0] == y[:, 4], y[:, 5], y[:, 4])
            wins = (m.reshape(4, 24) > 0).sum(1)
            ok.append(
                bool(
                    wins.sum() >= 80
                    and min(wins) >= 17
                    and m.reshape(4, 24).mean(1).min() > 0
                )
            )
            assert ok[-1] == doc["originals"][2 * i + z]["ok"]

    def donor_valid(i, z, k):
        b, c, w, q = p.indices(i)
        j = (
            24 + 16 * b + 4 * (3 if k.startswith("novel") else c) + 2 * w + q
            if k != "home"
            else i
        )
        v = 1 - z if k in ("reversed", "novelRev") else z
        return (
            ok[2 * j + v]
            and ok[2 * (j ^ 1) + v]
            and ok[2 * i + z]
            and ok[2 * (i ^ 1) + z]
        )

    groups = {}
    count = 0
    for n, row in enumerate(doc["rows"]):
        i, z = divmod(n, 2)
        status = {k: donor_valid(i, z, k) for k in p.SOURCES}
        assert row["ready"] == status
        for read in p.READS:
            y = {k: result(i, z, read, k) for k in p.NAMES}
            g = {k: t[:, 0] - t[:, 1] for k, t in y.items()}
            for k, t in y.items():
                hit = (t[:, 0] == t[:, 4]) & (t[:, 4] > t[:, 5])
                assert row[read]["events"][k]["wins"] == hit.sum()
            for k, d in independent(g).items():

                def control(t, k=k, g=g):
                    def shift(key):
                        return g[key + t + "P"] - g[key + t + "N"]

                    if k in p.LOCAL:
                        return np.maximum(
                            abs(g["home" + t + "P"] - g["mid"]),
                            abs(g["home" + t + "N"] - g["mid"]),
                        )
                    if k == "identity":
                        return abs(shift("same") - shift("reversed")) / 2
                    if k == "novelOrder":
                        return abs(shift("novel") - shift("novelRev")) / 2
                    return abs(shift(k))

                tests = row[read]["tests"][k]
                deps = (
                    ("home",)
                    if k in p.LOCAL
                    else {
                        "identity": ("same", "reversed"),
                        "novelOrder": ("novel", "novelRev"),
                    }.get(k, (k,))
                )
                valid = all(status[t] for t in deps)
                matched = all(row["geometry"][t]["matched"] for t in deps)
                assert tests["eligible"] == valid
                limit = np.zeros_like(d)
                for bar, t in zip(p.BARS, ("", "R", "6", "B"), strict=True):
                    if t:
                        limit = np.maximum(limit, control(t))
                    for side, v in [("positive", d), ("negative", -d)]:
                        audit_tail(
                            v - limit, tests[bar][side], valid and (matched or not t)
                        )
                        count += 1
                groups.setdefault((row["context"], read, k), []).append(d)
    assert count == 9984
    w = r.weights()
    for (c, read, k), x in groups.items():
        paired = np.asarray(x).reshape(2, 8, 96).mean(1).flatten()
        l, m, h = doc["summary"][c]["ci"][read + "." + k]
        assert m == pytest.approx(paired.mean(), abs=1e-10)
        assert np.allclose([l, h], np.quantile(w @ paired, [0.025, 0.975]), atol=1e-10)
