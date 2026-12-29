"""Preserve the difference between wrong-end answers and a causal route."""

import numpy as np

from experiments.cale import causal_gate_report as gate
from experiments.cale import causal_mirror as p
from experiments.cale import causal_project_report as project
from experiments.cale import causal_recenter_report as rc
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

FROZEN = "6efa6b3e10148659a30bd9fc059ead4b36f9d05c3b1695099c1b374a26ed7a6d"
NAMES = ("A_right", "B_right", "A_left", "B_left")


def audit(out, rows):
    states = {"base": {}, "key_word": {}, "key_side": {}}
    worst = {"rotate": 0.0, "random": 0.0}
    for i in p.weight.order.SHARDS:
        entries = preflight.read(out / f"part-{i}.json")["diagnostics"]
        check(
            len(entries) == 32
            and [j for b in entries for j in b["ids"]]
            == [r["id"] for r in rows if r["block"] % 3 == int(i)],
            "missing trace",
        )
        for b in entries:
            for k, q in states.items():
                x = np.asarray(b[k])
                check(x.shape == (8, 4) and np.isfinite(x).all(), "wrong projections")
                q.update(zip(b["ids"], b[k], strict=True))
            for k, limit in (("rotate", 0.05), ("random", 0.03)):
                for suffix in p.DONORS:
                    e = b[k + "_" + suffix]
                    check(
                        len(e) == 8 and all(0 <= v < limit for v in e), "wrong matching"
                    )
                    worst[k] = max(worst[k], max(e))
    return states, worst


def metric(rows, data):
    x = np.asarray([data[r["id"]] for r in rows])
    gold = np.array([r["gold"] for r in rows])
    opposite = np.array([r["mirror"] for r in rows])
    ii = np.arange(len(rows))
    return x[ii, gold] - x[ii, opposite]


def outcomes(rows, data):
    x = np.asarray([data[r["id"]] for r in rows])
    top = x.argmax(1)
    tied = (x == x.max(1, keepdims=True)).sum(1) > 1
    positions = np.asarray(
        [r["list"].index(r["options"][j]) for r, j in zip(rows, top, strict=True)]
    )
    hit = top == [r["gold"] for r in rows]
    mirror = (top == [r["mirror"] for r in rows]) & ~tied
    summary = {
        "positions": np.bincount(positions, minlength=4).tolist(),
        "unique_positions": np.bincount(positions[~tied], minlength=4).tolist(),
        "correct": int(hit.sum()),
        "unique_correct": int((hit & ~tied).sum()),
        "unique_mirror": int(mirror.sum()),
        "ties": int(tied.sum()),
    }
    return summary, hit.astype(float), mirror.astype(float)


def evidence(terms):
    stats = {k: rc.stats(z) for k, z in terms.items()}
    return {"tests": stats, "passes": all(a["passes"] for a in stats.values())}


def route(scores, states, d, sign):
    shift = {k: sign * (scores[k + "_" + d] - scores["base"]) for k in p.EDITS}
    diffs = {k: shift[k] for k in ("full", "axis", "key", "via", "rest")}
    diffs.update(
        net=shift["axis"] - abs(shift["random"]),
        key_net=shift["key"] - abs(shift["rotate"]),
        loss=shift["key"] - shift["rest"],
        signal=sign * (states["key_" + d] - states["base"]),
    )
    tests = {k: rc.stats(v) for k, v in diffs.items()}

    def valid(*keys):
        return all(tests[k]["passes"] for k in keys)

    return {
        "tests": tests,
        "projection": valid("full", "axis", "net"),
        "key": valid("key", "key_net"),
        "mediated": valid("key", "key_net", "via", "loss"),
    }


def analyze(rows, scores, states, rank):
    cells = {}
    arrays = []
    for j, (form, name) in enumerate(zip(p.FORMS, NAMES, strict=True)):
        batch = [x for x in rows if x["form"] == form and x["k"] == rank]
        check([r["block"] for r in batch] == list(range(48)), "wrong list order")
        m = {k: metric(batch, data) for k, data in scores.items()}
        z = {k: metric(batch, data) for k, data in states.items()}
        raw, hit, mirror = outcomes(batch, scores["base"])
        arrays.append((m["base"], hit, mirror))
        cells[name] = {
            "base": raw,
            "margin": rc.stats(m["base"]),
            "signal": rc.stats(z["base"]),
            "word": route(m, z, "word", 1 if j % 2 else -1),
            "side": route(m, z, "side", -1),
            "changed": {
                k: outcomes(batch, scores[k])[0]
                for k in (
                    "full_word",
                    "axis_word",
                    "key_word",
                    "via_word",
                    "full_side",
                    "axis_side",
                    "key_side",
                )
            },
        }
    a, b, c, d = arrays
    mirror = evidence(
        {
            "mirror_margin": -b[0],
            "above_half": b[2] - 0.5,
            "positive_A": a[0],
            "more_correct": a[1] - b[1],
        }
    )
    direction = evidence({"gap": ((a[0] + c[0]) - (b[0] + d[0])) / 2})
    word_choices = [cells[n]["word"] for n in NAMES[:2]]
    side_choices = [cells[n]["side"] for n in NAMES[::2]]
    eligible = all(v[1].mean() > 0.25 and v[0].mean() > 0 for v in (a, c))
    return {
        "cells": cells,
        "mirror": mirror,
        "direction": direction,
        "word": {
            k: mirror["passes"] and all(v[k] for v in word_choices)
            for k in ("projection", "key", "mediated")
        },
        "side": {
            k: bool(eligible) and all(v[k] for v in side_choices)
            for k in ("projection", "key", "mediated")
        },
    }


def report(out):
    p.project.locked(out.parent)
    rows, scores = gate.read_trials(out, p, FROZEN)
    states, worst = audit(out, rows)
    for d in p.DONORS:
        check(scores["key_" + d] == scores["restore_" + d], "failed replay")
    r = {"scores": lab_plan.digest(scores), "rules": FROZEN, "worst": worst}
    for g in ("ko", "en"):
        batch = [v for v in rows if v["lang"] == g]
        r[g] = {str(k): analyze(batch, scores, states, k) for k in (1, 2)}
    return r


if __name__ == "__main__":
    project.main(p.NAME, report)
