"""Separate instruction associations, reciprocal transport, true choices and reuse."""

import numpy as np

from experiments.cale import pivot_crossroads_report as common
from experiments.cale import pivot_initials_verify as v
from experiments.cale.causal_stats import check

p, stats = v.p, common.stats
PATCHES = tuple(k for k in p.START if k.startswith("word") or k in p.SITES)
GEOM = ("axis", "rest", "mean", "rotation")


def eligibility(z):
    win = stats.wins(z)
    gap = z[..., 0] - np.where(z[..., 0] == z[..., 5], z[..., 6], z[..., 5])
    check(np.array_equal(win, gap > 0), "margin")
    q = gap.reshape(2, 4, 24, 2, 2)
    hits = (q > 0).sum(2)
    n = hits.sum(1)
    lead = q.mean(2)
    ok = (n >= 80) & (hits.min(1) >= 17) & (lead.min(1) > 0)
    return {
        "pass": bool(ok.all()),
        "failed": np.argwhere(~ok).tolist(),
        "min96": int(n.min()),
        "min24": int(hits.min()),
        "minLead": float(lead.min()),
    }


def features(z):
    u, c, a, d = np.moveaxis(z[..., 9:13], -1, 0)
    ref = (a + d) * 0.5
    return {"U-C": u - c, "U-ref": u - ref, "ref-C": ref - c}


def baseline(native, counts):
    out = {}
    for k, x in features(native).items():
        delta = stats.count(x[0] - x[1])
        out[k] = {
            "means": x.reshape(2, -1).mean(1).tolist(),
            "change": stats.ratio(delta, np.full(192, 4), counts),
            "positive": stats.sign(delta),
            "negative": stats.sign(-delta),
        }
    return out


def identity(z):
    return np.where(z[..., 5] > z[..., 6], z[..., 3], -1)


def choice(n, d, z):
    a, b, r = map(identity, (n, d, z))
    win, goal, now = map(stats.wins, (n, d, z))
    changed = (a != b) & (a >= 0) & (b >= 0)
    moved = (a != r) & (a >= 0) & (r >= 0)
    missed = changed & (r != b)

    def number(v):
        return int(v.sum())

    out = {
        "won": number(now),
        "byBlock": now.reshape(2, -1).sum(1).tolist(),
        "gained": number(now & ~win),
        "lost": number(~now & win),
        "ties": number(r < 0),
        "same": number((r == b) & (b >= 0)),
        "goalChanges": number(changed),
        "matched": number(changed & ~missed),
        "new": number(moved & ~changed),
        "other": number(moved & changed & missed),
        "sameCorrectness": number(now == goal),
    }
    for letter in p.LETTERS:
        token = ord(letter) - 33
        old = a == token
        at = r == token
        out[letter] = [
            number(at),
            number(at & old),
            number(at & ~old),
            number(at & (b == token)),
            number(stats.count(at) > 0),
        ]
    return out


def actual(tab):
    n = tab["native"]
    d = n[::-1]
    same = identity(n)
    moves = {}
    for a in p.LETTERS:
        old = same[0] == ord(a) - 33
        for b in p.LETTERS:
            hit = old & (same[1] == ord(b) - 33)
            moves[a + b] = int(hit.sum())
    return {
        "transitions": moves,
        "sides": [
            {k: choice(n[s], d[s], z[s]) for k, z in tab.items()} for s in (0, 1)
        ],
    }


def compare(a, b):
    # a,b are SSE reductions relative to a shared baseline, per stem.
    return {"greater": stats.sign(a - b)}


def gate(a, b, den):
    return {
        **compare(a, b),
        "over": stats.sign(2 * a - den),
        "under": stats.sign(den - 2 * b),
    }


def passed(checks):
    return all(c["pass"] for c in checks.values())


def score(tab, side, counts):
    n = tab["native"][side]
    d = tab["native"][1 - side]
    den = stats.count((n - d) ** 2)
    check(den.sum() > 0, "nonzero baseline")
    red = {key: den - stats.count((value[side] - d) ** 2) for key, value in tab.items()}
    info = {
        k: (
            stats.ratio(x, den, counts)
            if k not in GEOM
            else {"value": float(x.sum() / den.sum()), "interval": None, "draws": 0}
        )
        for k, x in red.items()
    }
    tests = {}
    for key in PATCHES:
        op = "~" + key
        tests[key] = gate(red[key], red[op], den)
        tests[op] = gate(red[op], red[key], den)
    tests["specific"] = {
        k: stats.sign(red["late"] - red[k]) for k in ("early", "markers")
    }
    passed_keys = [
        k
        for k, c in tests.items()
        if passed(c) and (k != "specific" or passed(tests["late"]))
    ]
    return {
        "values": info,
        "tests": tests,
        "passed": passed_keys,
        "sse": float(den.sum()),
    }


def reuse(tab, side):
    # Evaluate on held-out stems only. Shared donor means make naive p-values invalid.
    n = tab["native"][side]
    d = tab["late"][side]
    den = stats.count((n - d) ** 2)
    check(den.sum() > 0, "nonzero joint signal")
    errors = {k: stats.count((tab[k][side] - d) ** 2) for k in GEOM}
    blocks = []
    for sl in (slice(0, 96), slice(96, 192), slice(None)):
        power = float(den[sl].sum())
        check(power > 0, "positive block power")
        val = {k: 1 - float(e[sl].sum()) / power for k, e in errors.items()}
        floor = max(0.5, val["rest"], val["rotation"])
        blocks.append(
            {
                "values": val,
                "pass": min(val["axis"], val["mean"]) > floor and val["rest"] < 0.5,
            }
        )
    return {"blocks": blocks, "pass": all(b["pass"] for b in blocks[:2])}


def cell(y, proj, counts):
    # y[style,arm,stem,panel,placement,column]
    tab = dict(zip(p.ARMS, y.swapaxes(0, 1), strict=True))
    for k in PATCHES:
        tab["~" + k] = tab[k][::-1]
    tab["donor"] = tab["native"][::-1]
    cues = {k: z[..., 9] - z[..., 10] for k, z in tab.items()}
    b = baseline(tab["native"], counts)
    paths = [score(cues, s, counts) for s in (0, 1)]
    eligible = [eligibility(z) for z in tab["native"]]
    use = [reuse(cues, s) for s in (0, 1)]
    power, amp, _rest = np.moveaxis(proj, -1, 0)
    geometry = {
        "fraction": float((amp**2).sum() / power.sum()),
        "aligned": int((amp > 0).sum()),
        "reuse": use,
    }
    return {
        "baseline": b,
        "paths": paths,
        "accuracy": eligible,
        "choices": actual(tab),
        "projection": geometry,
        "pass": {
            "accuracy": all(a["pass"] for a in eligible),
            "positive": all(z["positive"]["pass"] for z in b.values()),
            "negative": all(z["negative"]["pass"] for z in b.values()),
            "reuse": all(z["pass"] for z in use),
            "common": sorted(set.intersection(*(set(x["passed"]) for x in paths))),
        },
    }


def analyze(cells):
    check(len(cells) == 8, "all strata")
    total = sum(
        2 * len(c["baseline"])
        + sum(len(t) for s in c["paths"] for t in s["tests"].values())
        for c in cells
    )
    check(total == 1808 and total < p.FAMILY == stats.p.FAMILY, "test family")
    out = {
        k: [i for i, c in enumerate(cells) if c["pass"][k]]
        for k in ("accuracy", "positive", "negative", "reuse")
    }
    out["common"] = sorted(set.intersection(*(set(c["pass"]["common"]) for c in cells)))
    out["tests"] = total
    return out


def summarize(y, proj, counts):
    check(
        y.shape == (8, 2, len(p.ARMS), 192, 2, 2, 13)
        and proj.shape == (8, 192, 2, 2, 3),
        "input axes",
    )
    cells = [cell(a, b, counts) for a, b in zip(y, proj, strict=True)]
    return {"arms": list(p.ARMS), "cells": cells, "results": analyze(cells)}


def run(root):
    y, proj, meta = v.load(root)
    counts = common.resample_counts(stats.old.draws(p))
    return {"spec": p.spec(), **meta, **summarize(y, proj, counts)}


if __name__ == "__main__":
    doc = run(p.ROOT)
    stats.write(p.ROOT / "pivot-initials.json", doc)
    print(doc["results"])
    for i, c in enumerate(doc["cells"]):
        print(i, c["pass"])
