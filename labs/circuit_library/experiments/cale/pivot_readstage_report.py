"""Measure non-additivity at each remaining operation, holding the two side paths fixed."""

from itertools import pairwise
from math import comb

import numpy as np

from experiments.cale import pivot_readstage_verify as v
from experiments.cale.causal_stats import check

p = v.p
stats = v.r.stats
STAGES = (*p.SITES, "score")
TAU = 0.025 / p.FAMILY
COMPARE = (("pair", "heads"), ("second", "single"), ("third", "second"))
FACTOR = (("3", "rot"), ("11", "rotRest"), ("11", "13"), ("7", "9"))


def sign(d):
    check(d.shape == (768,) and np.isfinite(d).all(), "paired")
    k = int((d > 0).sum())
    n = int((d != 0).sum())
    pval = sum(comb(n, j) for j in range(k, n + 1)) / (2**n)
    means = d.reshape(8, 96).mean(1)
    return {
        "positive": k,
        "negative": n - k,
        "means": means.tolist(),
        "p": pval,
        "pass": bool(means.min() > 0 and pval < TAU),
    }


def draws():
    rng = np.random.default_rng(p.SEED)
    return np.concatenate(
        [rng.multinomial(96, np.full(96, 1 / 96), size=p.DRAWS) for _ in range(8)],
        axis=1,
    ).astype(np.float64)


def estimate(bank, rule):
    return sum(bank[k] * c for k, c in p.RULES[rule].items())


def identity(z):
    return np.where(z[..., 5] > z[..., 6], z[..., 3].astype(int), -1)


def eligible(y):
    margin = y[..., 0] - np.where(y[..., 0] == y[..., 5], y[..., 6], y[..., 5])
    q = margin.reshape(-1, 4, 24)
    hits = (q > 0).sum(2)
    return {
        "min96": int(hits.sum(1).min()),
        "min24": int(hits.min()),
        "lead": float(q.mean(2).min()),
        "pass": bool(
            hits.min() >= 17 and hits.sum(1).min() >= 80 and q.mean(2).min() > 0
        ),
    }


def score(bank, samples):
    truth = bank["15"]
    den = (truth - bank["1"]) ** 2
    computed = {**bank, **{"score." + k: estimate(bank, k) for k in p.RULES}}
    se = {k: (x - truth) ** 2 for k, x in computed.items()}
    errors = {
        k: den - e
        for k, e in se.items()
        if k in p.GRID or k in ("rot", "rotRest") or "." in k
    }
    scores = v.r.values(errors, den, samples)
    tests = {}
    for site in STAGES:
        for rule in p.RULES:
            label = site + "." + rule
            tests[label] = sign(den - 2 * se[label])
        for a, b in COMPARE:
            tests[f"{site}.{a}>{b}"] = sign(se[site + "." + b] - se[site + "." + a])
    for a, b in pairwise(STAGES):
        for key in p.RULES:
            diff = se[b + "." + key] - se[a + "." + key]
            tests[f"{key}.{a}>{b}"] = sign(diff)
            tests[f"{key}.{b}>{a}"] = sign(-diff)
    for a, b in FACTOR:
        tests[f"{a}>{b}"] = sign(se[b] - se[a])
    tests["3>rot@7"] = sign(
        (bank["rot"] - bank["7"]) ** 2 - (bank["3"] - bank["7"]) ** 2
    )
    return {
        "scores": scores,
        "tests": tests,
        "passed": sorted(k for k, z in tests.items() if z["pass"]),
    }


def appear(x):
    return [int(x.sum()), int(x.any(0).sum())]


def compare(pred, true, mask):
    return [
        int(v.sum())
        for v in (
            mask & true,
            mask & pred & true,
            mask & pred & ~true,
            mask & ~pred & true,
        )
    ]


def behavior(bank, dist):
    actual = bank["15"]
    win = stats.wins(bank["native"])
    target = identity(actual)
    yes = target == 32
    trigger = win & yes
    retained = win & stats.wins(actual)
    gaps = {k: z[..., 9] - z[..., 0] for k, z in bank.items()}
    high = gaps["15"]
    rule_results = {}
    for rule in p.RULES:
        result = {}
        for site in STAGES:
            name = site + "." + rule
            # A positive margin only predicts a threshold crossing.
            # A decision is available only when a model ran through the head.
            pred = estimate(gaps, rule) if site == "score" else gaps[name]
            crossed = compare(pred > 0, high > 0, win)
            row = {
                "gap": crossed,
                "mae": float(np.abs(pred - high)[win].mean()),
                "marginTies": int(((pred == 0) & win).sum()),
            }
            if site == "score":
                row.update(forecast=compare(pred > 0, yes, win))
            else:
                observed = bank[name]
                choice = identity(observed)
                x = dist[:, p.SITES.index(site)]
                err = x[..., tuple(p.RULES).index(rule) + 1]
                check(x[..., 0].sum() > 0, "nonzero read")
                strict = compare(choice == 32, yes, win)
                mismatch = win & (choice != target)
                row.update(
                    strict=strict,
                    allMismatch=appear(mismatch),
                    changed=appear(win & (choice != 32) & yes),
                    extra=appear(win & (choice == 32) & ~yes),
                    hiddenRatio=float(err.sum() / x[..., 0].sum()),
                    hiddenExact=int((err == 0).sum()),
                    recordsExact=int((observed == actual).all(-1).sum()),
                    exactA=bool(strict[0] and not strict[2] and not strict[3]),
                    exactAll=bool(strict[0] and not mismatch.any()),
                    ties=int(((choice < 0) & win).sum()),
                )
            result[site] = row
        rule_results[rule] = result
    factors = {}
    for key in (*p.GRID, "rot", "rotRest", "h2", "h3"):
        y = bank[key]
        choice = identity(y)
        correct = stats.wins(y)
        factors[key] = {
            "lost": appear(win & (choice == 32)),
            "same": appear(trigger & (choice == 32)),
            "rescued": appear(trigger & correct),
            "new": appear(retained & ~correct),
            "extraA": appear(win & ~yes & (choice == 32)),
            "ties": int((choice < 0).sum()),
            "allMismatch": appear(win & (choice != target)),
        }
    return {
        "eligible": int(win.sum()),
        "total": int(win.size),
        "cases": appear(trigger),
        "cohorts": trigger.reshape(3, 4, 192).sum((0, 2)).tolist(),
        "ties": int(((target < 0) & win).sum()),
        "predictions": rule_results,
        "factors": factors,
    }


def assess(rows, dist, boot):
    panel = dict(zip(p.ARMS, rows.transpose(1, 0, 2, 3), strict=True))
    cells = []
    for y in rows:
        b = dict(zip(p.ARMS, y, strict=True))
        metrics = {}
        for label, z in (
            ("gold", {k: s[:, 9] - s[:, 0] for k, s in b.items()}),
            ("BCD", {k: 3 * s[:, 9] - s[:, 10:13].sum(1) for k, s in b.items()}),
        ):
            metrics[label] = score(z, boot)
        cells.append({"original": eligible(b["native"]), "metrics": metrics})
    ok = all(t["original"]["pass"] for t in cells)
    kept = set.intersection(
        *(set(m["passed"]) for t in cells for m in t["metrics"].values())
    )
    return {
        "cells": cells,
        "eligible": ok,
        "confirmed": sorted(kept) if ok else [],
        "choices": behavior(panel, dist),
    }


def run(root):
    inputs, dist, controls, audit = v.collect(root)
    boot = draws()
    results = {
        k: assess(inputs[i : i + 3], dist[i : i + 3], boot)
        for k, i in (("ko", 0), ("ko2", 3), ("en", 6))
    }
    n = sum(
        len(m["tests"])
        for t in results.values()
        for c in t["cells"]
        for m in c["metrics"].values()
    )
    check(n == 2178 and n < p.FAMILY, "family")
    extra = []
    for key, z in zip(p.CHECKS, controls, strict=True):
        bank = dict(zip(p.ARMS, z, strict=True))
        extra.append(
            {
                "role": list(key),
                "baseline": eligible(bank["native"]),
                "original": int(stats.wins(bank["native"]).sum()),
                "shifted": int(stats.wins(bank["15"]).sum()),
                "changeA": int(
                    (identity(bank["15"]) == 32).sum()
                    - (identity(bank["native"]) == 32).sum()
                ),
            }
        )
    return {
        "tests": n,
        "results": results,
        "controls": extra,
        "replicated": sorted(
            set(results["ko"]["confirmed"]) & set(results["ko2"]["confirmed"])
        ),
        **audit,
    }


if __name__ == "__main__":
    doc = run(p.ROOT)
    stats.write(p.ROOT / "pivot-readstage.json", doc)
    for k, a in doc["results"].items():
        print(k, a["eligible"], len(a["confirmed"]), a["choices"]["cases"])
