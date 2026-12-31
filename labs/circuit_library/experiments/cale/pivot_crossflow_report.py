"""Paired causal comparisons with nested controls, translated effects and restoration."""

import json

import numpy as np

from experiments.cale import full
from experiments.cale import pivot_chicory_report as old
from experiments.cale import pivot_crossflow as p
from experiments.cale import pivot_crossflow_audit as audit
from experiments.cale.causal_stats import check

POLARITY = ("negative", "positive")
METHODS = ("native", "fp64")
interleave = old.prev.prior.interleave


def compare(d, penalty, valid):
    result = {"mean": float(d.mean()), "valid": bool(valid)}
    for sign, name in zip((-1, 1), POLARITY, strict=True):
        t = old.prev.evidence(sign * d - penalty)
        t["passed"] = bool(
            valid
            and t["p"] < 0.025 / p.FAMILY
            and t["mean"] > 0
            and min(t["quarters"]) > 0
        )
        result[name] = t
    return result


def contrasts(g, ok, geo):
    # g contains gaps after subtracting the original in the same example.
    total = g["swap"]
    out = {}

    def add(k, d, penalty=0, need=()):
        valid = ok and all(geo[t]["matched"] for t in need)
        out[k] = compare(d, penalty, valid)

    def maximum(names):
        return np.max([abs(g[k + s]) for k in names for s in ("R", "L")], axis=0)

    def size(k):
        return (abs(g[k + "R"]) + abs(g[k + "L"])) / 2

    add("total", total, maximum(p.ROTATIONS), p.ROTATIONS)
    for label, control in (("withinOnly", "within"), ("retained", "between")):
        add(label, total, maximum([control]), [control])
    for left, right in (
        ("between", "within"),
        ("between", "joint"),
        ("joint", "within"),
    ):
        add(left + right.title(), size(left) - size(right), need=[left, right])
    add("valueGain", abs(g["value"]) - abs(g["gain"]))
    for name, other in [("value", "gain"), ("gain", "value")]:
        add(name + "Share", g[name], abs(total) / 2)
        add(name + "Need", total - g[other], abs(total) / 2)
    add(
        "induce",
        g["put22"],
        np.maximum.reduce([abs(g["put" + s]) for s in ("21", "23", "R", "L")]),
        ["put"],
    )
    add(
        "restore",
        total - g["hold22"],
        np.maximum.reduce([abs(total - g["hold" + s]) for s in ("21", "23", "R", "L")]),
        ["hold"],
    )
    add("cue", g["cue"], maximum(["cue"]), ["cue"])
    check(set(out) == set(p.TESTS), "all tests")

    def pos(k):
        return out[k]["positive"]["passed"]

    def neg(k):
        return out[k]["negative"]["passed"]

    verdict = {
        "feature": pos("betweenWithin") and pos("betweenJoint"),
        "value": neg("withinOnly")
        and pos("valueGain")
        and neg("valueShare")
        and neg("valueNeed"),
        "gain": neg("withinOnly")
        and neg("valueGain")
        and neg("gainShare")
        and neg("gainNeed"),
    }
    return {
        "tests": out,
        "verdict": verdict,
        "means": {k: float(v.mean()) for k, v in g.items()},
    }


def cell(jobs, i, z):
    def get(key, name, j=i):
        return interleave([job[j][key][name] for job in jobs], z)

    b, c, w, _ = p.indices(i)
    geo, error = audit.quality(jobs, i, z)
    ok = all(
        old.prev.prior.eligible(old.metrics(get("live", "native", j)))
        for j in (i, i ^ 1)
    )
    data = {
        "block": b + 1,
        "context": c,
        "word": p.LABELS[w],
        "cue": p.CUE[p.position(i)][0],
        "code": p.CODES[c][z],
        "row": i,
        "placement": z,
        "eligible": ok,
        "geometry": geo,
        "rms": error,
    }
    stats = {}
    span = interleave(
        [np.array(job[i]["span"]).reshape(64, 14) for job in jobs], z
    ).reshape(96, 7, 2)
    for read in p.READS:
        scores = {k: get(read, k) for k in p.NAMES}
        base = scores["native"]
        data[read] = {
            "events": {k: old.transitions(base, v) for k, v in scores.items()}
        }
        for j, method in zip((0, 6), METHODS, strict=True):
            x = base[:, j] - base[:, j + 1]
            g = {k: v[:, j] - v[:, j + 1] - x for k, v in scores.items()}
            data[read][method] = contrasts(g, ok, geo)
            stats[read, method] = g
    return data, stats, span


def matrix(g):
    # Output ordered by receiver, source, stem.
    return np.array(
        [[g[r][("put22", *p.CROSS)[r ^ s]] for s in range(4)] for r in range(4)]
    )


def wording(m, natural):
    check(m.shape == (4, 4, 96) and natural.shape == (4, 96), "word matrix")

    def frame(a):
        return (a[2] + a[3] - a[0] - a[1]) / 2

    def verb(a):
        return (a[1] + a[3] - a[0] - a[2]) / 2

    diag = np.array([m[i, i] for i in range(4)])
    a, b, c, d = diag
    source, receiver = m.mean(0), m.mean(1)
    return dict(
        zip(
            p.WORD_TESTS,
            [
                a,
                d,
                d - a,
                a,
                b,
                c,
                d,
                frame(diag),
                verb(diag),
                d - c - b + a,
                frame(source),
                frame(receiver),
                verb(source),
                verb(receiver),
                frame(natural),
                verb(natural),
            ],
            strict=True,
        )
    )


def block(cells, read, method):
    check(len(cells) == 16, "word coverage")
    groups = []
    for i in range(4):
        panel = cells[4 * i : 4 * i + 4]
        check(all(x[0]["word"] == p.LABELS[i] for x in panel), "word order")
        groups.append(
            {k: np.mean([x[1][read, method][k] for x in panel], 0) for k in p.NAMES}
        )
    m = matrix(groups)
    nat = np.array([g["cue"] for g in groups])
    diffs = wording(m, nat)
    ok = all(x[0]["eligible"] for x in cells)
    valid = ok and all(
        v is not None and v <= 0.05 for x in cells for v in x[0]["rms"].values()
    )
    tests = {
        k: compare(d, 0, valid if k.startswith(("source", "receiver")) else ok)
        for k, d in diffs.items()
    }

    def hits(neg, pos):
        return all(tests[k]["negative"]["passed"] for k in neg) and all(
            tests[k]["positive"]["passed"] for k in pos
        )

    verdict = {
        "original": hits(["originalState"], ["originalPrint", "originalDiff"]),
        "frame": hits(
            ["listState", "listPrint"], ["sequenceState", "sequencePrint", "frame"]
        ),
        "verb": hits(
            ["listState", "sequenceState"], ["listPrint", "sequencePrint", "verb"]
        ),
    }
    detail = {
        "tests": tests,
        "transport": valid,
        "matrix": m.mean(-1).tolist(),
        "verdict": verdict,
    }
    return detail, diffs, m


def weights():
    rng = np.random.default_rng(p.SEED)
    return (
        np.hstack(
            [rng.multinomial(96, np.full(96, 1 / 96), size=p.DRAWS) for _ in range(2)]
        )
        / 192
    )


def effects(g):
    h = {k: g[k] for k in ("swap", "value", "gain", "put22", "cue", "hold22")}
    h.update(
        valueNeed=g["swap"] - g["gain"],
        gainNeed=g["swap"] - g["value"],
        interaction=g["swap"] - g["gain"] - g["value"],
        restore=g["swap"] - g["hold22"],
    )
    for k in p.ROTATIONS:
        h[k] = (abs(g[k + "R"]) + abs(g[k + "L"])) / 2
    return h


def summarize(parts, w, read, method):
    panels = parts[:16], parts[16:]
    records = [x[0][read][method] for x in parts]
    blocks = [block(panel, read, method) for panel in panels]
    d = {}
    for k in p.WORD_TESTS:
        d[k] = np.concatenate([b[1][k] for b in blocks])
    for r in range(4):
        for s in range(4):
            d[f"transfer{r}{s}"] = np.concatenate([b[2][r, s] for b in blocks])
    groups = [
        {k: np.mean([x[1][read, method][k] for x in panel], 0) for k in p.NAMES}
        for panel in panels
    ]
    d.update(effects({k: np.concatenate([g[k] for g in groups]) for k in p.NAMES}))
    ci = old.interval(w, np.stack(list(d.values()), axis=1))
    passes = {
        s: {k: sum(x["tests"][k][s]["passed"] for x in records) for k in p.TESTS}
        for s in POLARITY
    }
    verdict = {
        k: sum(x["verdict"][k] for x in records) for k in ("value", "gain", "feature")
    }
    words = {
        k: sum(x[0]["verdict"][k] for x in blocks)
        for k in ("original", "verb", "frame")
    }
    return {
        "ci": dict(zip(d, ci.tolist(), strict=True)),
        "passes": passes,
        "cells": verdict,
        "wording": words,
        "blocks": [b[0] for b in blocks],
    }


def context(parts, w):
    check(
        len(parts) == 32 and [x[0]["block"] for x in parts] == [1] * 16 + [2] * 16,
        "blocks",
    )
    span = np.vstack(
        [np.mean([x[2] for x in panel], 0) for panel in (parts[:16], parts[16:])]
    )
    labels = ["swap", *p.ROTATIONS]
    movement = np.concatenate(
        [span[:, :1, :], span[:, 1:, :].reshape(192, 3, 2, 2).mean(2)], 1
    )
    denom = movement[:, :, 0]
    numer = movement[:, :, 1]
    check((denom > 0).all(), "span denominator")
    ratios = (w @ numer) / (w @ denom)
    bounds = np.quantile(ratios, [0.025, 0.975], axis=0)
    cis = np.stack([bounds[0], numer.sum(0) / denom.sum(0), bounds[1]], 1)
    result = {
        "span": dict(zip(labels, cis.tolist(), strict=True)),
        "eligible": sum(v[0]["eligible"] for v in parts),
    }
    for read in p.READS:
        result[read] = {method: summarize(parts, w, read, method) for method in METHODS}
        result[read]["events"] = {
            k: {
                s: sum(v[0][read]["events"][k][s] for v in parts)
                for s in ("wins", "lost", "gained", "ties")
            }
            for k in p.NAMES
        }
    return result


def run(root=p.ROOT):
    jobs, hashes = audit.load(root)
    cells = [cell(jobs, i, z) for i in range(p.CELLS) for z in (0, 1)]
    w = weights()
    summary = [context([x for x in cells if x[0]["context"] == c], w) for c in range(3)]
    rows = [x[0] for x in cells]
    tests = 0
    for read in p.READS:
        for method in METHODS:
            tests += sum(len(row[read][method]["tests"]) for row in rows)
            tests += sum(
                len(b["tests"]) for u in summary for b in u[read][method]["blocks"]
            )
    check(tests * 2 == p.TAILS, "test family")
    return {"spec": p.spec(), "hashes": hashes, "summary": summary, "rows": rows}


if __name__ == "__main__":
    doc = old.stable(run())
    full.atomic(
        p.ROOT / "pivot-crossflow.json",
        json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n",
    )
    for read in p.READS:
        u = doc["summary"][0][read]["native"]
        print(read, u["cells"], u["wording"], u["passes"]["negative"], flush=True)
