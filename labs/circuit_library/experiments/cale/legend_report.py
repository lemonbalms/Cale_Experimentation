"""Rebuild paired choice decisions, controls and retention from every unscreened row."""

import json

import numpy as np

from experiments.cale import binding_screen as b
from experiments.cale import lab_plan, preflight
from experiments.cale import legend_freeze as z
from experiments.cale import legend_plan as m
from experiments.cale import legend_screen as s
from experiments.cale.causal_stats import check

SHAPE = b.DIMS
ROT = ("_0", "_1")
PATHS = ("full", "last", "prefix")
METRICS = ("score", "choice")
NAMES = (
    {"base", "restore"}
    | {d + "_" + k for d in z.DONORS for k in (*z.TERMS, "reset")}
    | {d + "_" + k + t for d in z.DONORS for k in z.NORM for t in ROT}
    | {"weight_" + g + "_" + path for g in z.FILTERS for path in PATHS}
)


def read(root, seed):
    rules = z.verify(root, seed)
    folder = root / m.SEEDS[seed]
    rows, raw, plain = s.native(folder, seed, rules["form"], rules)
    index = {r["id"]: i for i, r in enumerate(rows)}
    scores = {k: np.full((len(rows), 4), np.nan) for k in NAMES}
    info = {
        d: {site: np.full((len(rows), 3), np.nan) for site in ("r", "v")}
        for d in z.DONORS
    }
    hashes = []
    max_error = 0.0
    for j in range(3):
        data = preflight.read(folder / f"run-{j}.json")
        check(
            data["baseline"] == plain[j] and data["rules"] == lab_plan.digest(rules),
            "mismatched reference",
        )
        hashes.append(lab_plan.digest(data))
        ids = [r["id"] for r in rows if r["block"] % 3 == j]
        by = data["scores"]
        check(set(by) == NAMES and len(data["logs"]) == 64, "arm coverage")
        for name, record in by.items():
            check(set(record) == set(ids), "score ids")
            x = np.array([record[k] for k in ids])
            check(x.shape == (512, 4) and np.isfinite(x).all(), "finite logits")
            scores[name][[index[k] for k in ids]] = x
        for i, log in enumerate(data["logs"]):
            names = ids[8 * i : 8 * i + 8]
            check(
                log["ids"] == names and set(log["sites"]) == set(z.DONORS),
                "wrong batch",
            )
            for d, rec in log["sites"].items():
                check(set(rec["norm"]) == set(z.NORM), "controls")
                for err, length in rec["norm"].values():
                    check(
                        0 <= err <= 1e-9
                        and len(length) == 8
                        and np.isfinite(length).all(),
                        "bad lengths",
                    )
                    max_error = max(max_error, err)
                for k in ("r", "v"):
                    val = np.array(rec[k]["signed"])
                    check(
                        val.shape == (8, 3)
                        and np.isfinite(val).all()
                        and np.allclose(
                            np.linalg.norm(val, axis=1),
                            rec[k]["size"],
                            rtol=1e-9,
                            atol=1e-10,
                        ),
                        "components",
                    )
                    info[d][k][[index[t] for t in names]] = val
    scores = {k: v.reshape(*SHAPE, 4) for k, v in scores.items()}
    for name in ("base", "restore", *(d + "_reset" for d in z.DONORS)):
        check(np.array_equal(scores[name], raw), "score recovery")
    for d, mask in z.DONORS.items():
        x = info[d]["r"]
        check(
            np.allclose(x, -x[np.arange(len(x)) ^ mask], atol=1e-8),
            "non-reciprocal R change",
        )
    return (
        rows,
        scores,
        info,
        {"plain": plain, "edited": hashes, "rotation_error": max_error},
    )


def contrast(x, y):
    before = b.common.winner(x)
    after = b.common.winner(y)
    return (before < 4) & (after < 4) & (before != after)


def counts(f, start):
    valid = start["tracked"]
    keep = (valid & f["tracked"]).sum(0)
    n = valid.sum(0)
    freq = keep / np.maximum(n, 1)
    k = np.unravel_index(freq.argmin(), freq.shape)
    return {
        "tracked": int(f["tracked"].sum()),
        "rival": int((f["choice"] == -1).sum()),
        "ties": int(f["ties"].sum()),
        "truth": int(f["truth"].sum()),
        "kept": int(keep.sum()),
        "flipped": int((valid & (f["choice"] == -1)).sum()),
        "min_keep": float(freq[k]),
        "min_cell": [int(i) for i in k],
        "min_pair": [int(keep[k]), int(n[k])],
    }


def bounds(x):
    r = b.bounds(x)
    loc = np.unravel_index(r["low"].argmin(), r["low"].shape)
    return {
        "mean": float(x.mean()),
        "min_panel": float(r["small_panel"].min()),
        "min_lower": float(r["low"].min()),
        "worst": [int(i) for i in loc],
        "passed": bool(r["low"].min() > 0 and r["small_panel"].min() > 0),
        "cells": {k: v.tolist() for k, v in r.items()},
    }


def compare(f, k, controls, origin="base", direction=1):
    out = {}
    for metric in METRICS:
        a = f[origin][metric]
        effect = direction * (a - f[k][metric])
        trial = {"raw": bounds(effect)}
        for name in controls:
            trial[name] = bounds(effect - np.abs(a - f[name][metric]))
        out[metric] = {"pass": all(v["passed"] for v in trial.values()), "tests": trial}
    out["pass"] = all(out[k]["pass"] for k in METRICS)
    return out


def paired(f, k, other):
    out = {}
    for metric in METRICS:
        x = f[other][metric] - f[k][metric]
        out[metric] = bounds(x)
    out["pass"] = all(out[k]["passed"] for k in METRICS)
    return out


def grade(f, baseline):
    metrics = {}
    for d in z.DONORS:
        trials = {}
        for key in z.NORM:
            t = d + "_" + key
            trials[key] = compare(
                f,
                t,
                [t + suf for suf in ROT],
                d + "_rv" if key == "minus" else "base",
                -1 if key == "minus" else 1,
            )
        trials["other"] = paired(f, d + "_both", d + "_other")
        metrics[d] = trials
    for d, t in (("label", "slot"), ("slot", "label")):
        metrics[d]["alternative"] = paired(f, d + "_both", t + "_both")
    conclusions = {}
    for d, t in (("label", "slot"), ("slot", "label")):
        differential = baseline and all(
            metrics[d][k]["pass"]
            for k in ("both", "rv", "minus", "other", "alternative")
        )
        preserve = all(
            counts(f[q + "_both"], f["base"])["min_keep"] >= 0.9
            for q in (t, "value", "rank")
        )
        removal = counts(f[d + "_minus"], f["base"])["min_keep"] >= 0.9
        positive = all(
            metrics[q][k]["pass"]
            for q in ("standard", "particle", "source")
            for k in ("both", "rv", "minus")
        )
        conclusions[d] = {
            "differential": differential,
            "preserve": preserve,
            "removal": removal,
            "positive": positive,
            "selective": differential and preserve and removal and positive,
        }
    return metrics, conclusions


def one(root, seed):
    seal = z.verify(root, seed)
    rows, scores, info, refs = read(root, seed)
    native = s.grade(root / m.SEEDS[seed], seed, seal["form"], seal, True)
    status = native["grade"]["all"]["pass"]
    expected = b.keys(rows)
    f = {k: b.features(x, expected) for k, x in scores.items()}
    table = {k: counts(v, f["base"]) for k, v in f.items()}
    tests, conclusions = grade(f, status)
    physical = {}
    for n in (128, 32):
        for path in PATHS:
            tag = f"weight_{n}_target_{path}"
            others = [f"weight_{n}_control{i}_{path}" for i in (0, 1)]
            physical[tag] = compare(f, tag, others)
    changes = {}
    for k, x in scores.items():
        changes[k] = int(contrast(scores["base"], x).sum())
    match = f["base"]["tracked"].copy()
    for k in ("label", "slot"):
        match &= f[k + "_both"]["choice"] == (-1 if k == "label" else 1)
    matched = {"distinguish": int(match.sum())}
    for key, items in (("all_donors", z.DONORS),):
        for d in items:
            match &= f[d + "_both"]["choice"] == (-1 if d in z.FLIP else 1)
        matched[key] = int(match.sum())
    for d in ("label", "slot"):
        match &= f[d + "_minus"]["tracked"]
        for suf in ROT:
            match &= f[d + "_both" + suf]["tracked"]
    matched["also_rest_and_controls"] = int(match.sum())
    agreement = {}
    for d in z.DONORS:
        expected_label = -1 if d in z.FLIP else 1
        agreement[d] = {
            "both_and_prefix": int(
                contrast(scores[d + "_both"], scores[d + "_combined"]).sum()
            ),
            "both_hit": int((f[d + "_both"]["choice"] == expected_label).sum()),
            "with_prefix_hit": int(
                (f[d + "_combined"]["choice"] == expected_label).sum()
            ),
            "projected_rms": {
                k: float(np.mean(np.sum(x * x, axis=1)) ** 0.5)
                for k, x in info[d].items()
            },
        }
    return {
        "native": native,
        "refs": refs,
        "counts": table,
        "changed": changes,
        "decision": conclusions,
        "paired": matched,
        "agreement": agreement,
        "tests": tests,
        "weights": physical,
    }


def report(root=m.ROOT):
    discover = s.discover(root)
    check(
        discover == preflight.read(root / m.SEEDS[m.TRAIN] / "screen.json"),
        "discovery result",
    )
    lock = z.seal(root, s.select(discover), lab_plan.digest(discover))
    check(
        lock == z.verify(root, m.HELD[0]) == z.verify(root, m.HELD[1]),
        "condition drift",
    )
    history = m.history()
    records = {str(seed): one(root, seed) for seed in m.HELD}
    result = {
        "native": all(h["native"]["grade"]["all"]["pass"] for h in records.values())
    }
    for axis in ("label", "slot"):
        result[axis] = {
            k: all(h["decision"][axis][k] for h in records.values())
            for k in ("differential", "selective")
        }
    return {
        "signature": lab_plan.digest(lock),
        "history": history,
        "form": lock["form"],
        "decision": result,
        "cohorts": records,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            report(),
            sort_keys=True,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
        )
    )
