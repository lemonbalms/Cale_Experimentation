"""Recompute signed contrasts directly from interleaved measurements."""

import json
from math import comb

import numpy as np
import pytest

from experiments.cale import pivot_crossflow as p
from experiments.cale import pivot_crossflow_report as r


def test_overlapping_donors_and_receivers_do_not_exchange_roles():
    m = np.zeros((4, 4, 96))
    m[2:] += 2
    m[:, 1::2] -= 4
    m += 3
    diffs = r.wording(m, m[:, 0])
    assert np.all(diffs["sourceVerb"] == -4)
    assert np.all(diffs["receiverFrame"] == 2)
    for key in ("sourceFrame", "receiverVerb", "interaction"):
        assert not diffs[key].any()
    with pytest.raises(ValueError, match="word matrix"):
        r.wording(m[:2], m[:, 0])


def test_native_dominance_does_not_imply_specificity():
    geo = {k: {"matched": True} for k in (*p.ROTATIONS, "put", "hold", "cue")}
    g = {k: np.zeros(96) for k in p.NAMES}
    g["swap"] = g["value"] = np.full(96, -3.0)
    g["betweenR"] = np.full(96, 4.0)
    a = r.contrasts(g, True, geo)
    assert a["verdict"] == {"value": True, "gain": False, "feature": True}
    assert not a["tests"]["total"]["negative"]["passed"]
    assert a["tests"]["withinOnly"]["negative"]["passed"]
    geo["within"]["matched"] = False
    assert not any(r.contrasts(g, True, geo)["verdict"].values())


def test_wrong_crossed_energy_fails_before_scoring():
    rows = []
    for i in range(8):
        rows.append(
            {
                "coupling": {"22": [[i, 0, 0]] * 64},
                "errors": {
                    s: [[i ^ (2 * k), 0]] * 64 for k, s in enumerate(p.CROSS, 1)
                },
            }
        )
    for i in range(8):
        r.audit.transfer(rows, i)
    rows[0]["errors"]["frame"] = rows[0]["errors"]["verb"]
    with pytest.raises(ValueError, match="paired energy"):
        r.audit.transfer(rows, 0)


def test_full_block_pairs_each_stem_and_quarantines_translation_errors():
    rows = []
    for w in range(4):
        for _ in range(4):
            g = {k: np.zeros(96) for k in p.NAMES}
            for j, name in enumerate(("put22", *p.CROSS)):
                g[name] = np.full(96, 1.0 if (w ^ j) & 2 else -1.0)
            rows.append(
                (
                    {
                        "word": p.LABELS[w],
                        "eligible": True,
                        "rms": dict.fromkeys(p.CROSS, 0.03),
                    },
                    {("live", "native"): g},
                )
            )
    rec, _, matrix = r.block(rows, "live", "native")
    assert rec["verdict"] == {"original": True, "verb": False, "frame": True}
    assert (matrix[1, 3] == 1).all() and (matrix[2, 0] == -1).all()
    assert rec["tests"]["sourceFrame"]["positive"]["passed"]
    assert not rec["tests"]["receiverFrame"]["positive"]["passed"]
    rows[2][0]["rms"]["verb"] = 0.051
    withheld, _, _ = r.block(rows, "live", "native")
    assert withheld["verdict"] == rec["verdict"] and not withheld["transport"]
    assert not withheld["tests"]["sourceFrame"]["positive"]["passed"]


def signed(rec, x, control=0):
    assert rec["mean"] == pytest.approx(x.mean(), abs=1e-10)
    for s, sign in (("negative", -1), ("positive", 1)):
        t = rec[s]
        d = sign * x - control
        n = int(np.count_nonzero(d))
        pos = int((d > 0).sum())
        prob = sum(comb(n, k) for k in range(n - pos + 1)) / 2**n
        q = [int(np.sign(y).sum()) for y in np.split(d, 4)]
        assert t["quarters"] == q and t["positive"] == pos and t["ties"] == 96 - n
        assert t["mean"] == pytest.approx(d.mean(), abs=1e-10)
        assert t["p"] == pytest.approx(prob, abs=0, rel=1e-9)
        assert t["passed"] == bool(
            rec["valid"] and prob < 0.025 / 524288 and d.mean() > 0 and min(q) > 0
        )


def verify_contrasts(t, g):
    delta = g["swap"]
    z = {k: abs(g[k]) for k in g}
    low = np.maximum(z["withinL"], z["withinR"])
    old = np.maximum(z["betweenL"], z["betweenR"])
    mixed = np.maximum(z["jointL"], z["jointR"])
    signed(t["total"], delta, np.maximum.reduce((low, old, mixed)))
    signed(t["withinOnly"], delta, low)
    signed(t["retained"], delta, old)
    signed(t["valueGain"], z["value"] - z["gain"])
    for k, other in [("value", "gain"), ("gain", "value")]:
        signed(t[k + "Share"], g[k], z["swap"] / 2)
        signed(t[k + "Need"], delta - g[other], z["swap"] / 2)
    for a, b in [("between", "within"), ("between", "joint"), ("joint", "within")]:
        signed(
            t[a + b.title()], (z[a + "R"] + z[a + "L"] - z[b + "R"] - z[b + "L"]) / 2
        )
    ctrl = ["R", "L", "21", "23"]
    signed(t["induce"], g["put22"], np.maximum.reduce([z["put" + k] for k in ctrl]))
    signed(
        t["restore"],
        delta - g["hold22"],
        np.maximum.reduce([abs(delta - g["hold" + k]) for k in ctrl]),
    )
    signed(t["cue"], g["cue"], np.maximum(z["cueR"], z["cueL"]))


def verify_words(block, group):
    t = block["tests"]
    matrix = np.empty((4, 4, 96))
    order = [[0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]]
    for i, cols in enumerate(order):
        for j, label in zip(cols, ("put22", "verb", "frame", "both"), strict=True):
            matrix[i, j] = group[label][i]
    assert np.allclose(block["matrix"], matrix.mean(-1))
    a, b, c, d = group["put22"]
    for k, x in zip(
        (
            "originalState",
            "originalPrint",
            "originalDiff",
            "listState",
            "listPrint",
            "sequenceState",
            "sequencePrint",
            "interaction",
        ),
        (a, d, d - a, a, b, c, d, (d - c) - (b - a)),
        strict=True,
    ):
        signed(t[k], x)
    for name, arr in (
        ("", group["put22"]),
        ("source", matrix.mean(0)),
        ("receiver", matrix.mean(1)),
        ("native", group["cue"]),
    ):
        for key, v in (("Frame", [-1, -1, 1, 1]), ("Verb", [-1, 1, -1, 1])):
            signed(t[name + key if name else key.lower()], np.array(v) @ arr / 2)


@pytest.mark.skipif(
    not (p.ROOT / "pivot-crossflow.json").exists(), reason="local measurements only"
)
def test_all_tests_and_original_rank_transitions_from_worker_rows():
    jobs, hashes = r.audit.load(p.ROOT)
    doc = json.loads((p.ROOT / "pivot-crossflow.json").read_bytes())
    assert hashes == doc["hashes"] and len(doc["rows"]) == 96
    group = {}
    done = 0
    for n, row in enumerate(doc["rows"]):
        i, z = divmod(n, 2)
        assert (row["row"], row["placement"]) == (i, z)
        for read in p.READS:
            arms = {
                k: np.array(
                    [jobs[q % 3][i][read][k][2 * (q // 3) + z] for q in range(96)]
                )
                for k in p.NAMES
            }

            def hits(x):
                return (x[:, 4] > x[:, 5]) & (x[:, 0] == x[:, 4])

            ok = hits(arms["native"])
            for arm, x in arms.items():
                a = hits(x)
                assert row[read]["events"][arm] == {
                    "wins": a.sum(),
                    "lost": (ok & ~a).sum(),
                    "gained": (a & ~ok).sum(),
                    "ties": (x[:, 4] == x[:, 5]).sum(),
                }
            for method, j in (("native", 0), ("fp64", 6)):
                q = {k: a[:, j] - a[:, j + 1] for k, a in arms.items()}
                g = {k: v - q["native"] for k, v in q.items()}
                record = row[read][method]
                verify_contrasts(record["tests"], g)
                done += 28
                for k, v in g.items():
                    assert record["means"][k] == pytest.approx(v.mean(), abs=1e-10)
                    group.setdefault((row["context"], read, method, k), []).append(v)
    w = r.weights()
    for c, summary in enumerate(doc["summary"]):
        for read in p.READS:
            for method in ("native", "fp64"):
                values = {
                    k: np.array(group[c, read, method, k]).reshape(2, 4, 4, 96).mean(2)
                    for k in p.NAMES
                }
                for j, b in enumerate(summary[read][method]["blocks"]):
                    verify_words(b, {k: v[j] for k, v in values.items()})
                    done += 32
                for k in ("value", "swap", "gain", "put22", "cue"):
                    v = values[k].mean(1).flatten()
                    lo, m, hi = summary[read][method]["ci"][k]
                    assert m == pytest.approx(v.mean(), abs=1e-10)
                    assert np.allclose(
                        [lo, hi], np.quantile(w @ v, [0.025, 0.975]), atol=1e-10
                    )
    assert done == 11520
