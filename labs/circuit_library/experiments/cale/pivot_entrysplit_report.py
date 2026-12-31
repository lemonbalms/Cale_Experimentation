"""Audit both inherited positions and all strict choices before pooling exposures."""

import numpy as np

from experiments.cale import pivot_entrysplit as p
from experiments.cale import pivot_lagflow_report as prior
from experiments.cale import pivot_writebridge_verify as verifier
from experiments.cale.causal_stats import check

stats, base, sign = prior.stats, prior.base, prior.ref.sign
check(p.FAMILY == prior.p.FAMILY, "same test threshold")
WAYS = ("forward", "reverse")
FOCUS = [f"m{i}" for i in p.FOCUS]
ROT = {f"m{n}": k for k, n in (p.ROTATE | p.ENTRY).items()}
EDITS = [(f"m{i}", f"m{j}") for i, j in p.EDITS]
COMPARE = [*ROT.items(), *((i, j) for i, j in EDITS if (j, i) in EDITS)]


def direction(goal, arms, den, draws):
    red = {k: den - stats.count((x - goal) ** 2) for k, x in arms.items()}
    tests = {}
    for k in FOCUS:
        comp = f"m{31 - int(k[1:])}"
        tests[k] = {
            "over": sign(2 * red[k] - den),
            "under": sign(den - 2 * red[comp]),
            "lead": sign(red[k] - red[comp]),
        }
        if k in ROT:
            tests[k]["turn"] = sign(red[k] - red[ROT[k]])
    return {
        "scores": prior.values(red, den, draws),
        "tests": tests,
        "passed": [k for k, v in tests.items() if all(t["pass"] for t in v.values())],
        "increments": {i + "-" + j: sign(red[i] - red[j]) for i, j in EDITS},
    }


def gaps(left, right, fwd, rev, draws, j):
    def gap(a):
        return a[..., 0] - a[..., j]

    x, y = gap(left), gap(right)
    f, r = ({k: gap(z) for k, z in bank.items()} for bank in (fwd, rev))
    den = stats.count((y - x) ** 2)
    gain = {k: den - stats.count((f[k] - r[k] - (y - x)) ** 2) for k in p.MODES}
    return {
        "forward": direction(y, f, den, draws),
        "reverse": direction(x, r, den, draws),
        "swapped": prior.values(gain, den, draws),
        "tests": {k: sign(2 * gain[k] - den) for k in FOCUS},
    }


def tally(mask):
    return [int(mask.sum()), int((stats.count(mask) > 0).sum())]


def choices(left, right, fwd, rev):
    def best(y):
        return np.where(y[..., 5] > y[..., 6], y[..., 3], -1)

    x, y = best(left), best(right)
    move = (x >= 0) & (y >= 0) & (x != y)
    both, extra, utilities, rows = {}, {}, {}, {}
    for k in p.MODES:
        row = {}
        hits = []
        extras = []
        for way, start, end, z in (
            ("forward", x, y, fwd[k]),
            ("reverse", y, x, rev[k]),
        ):
            out = best(z)
            hits.append(move & (out == end))
            extras.append(~move & (start >= 0) & (out >= 0) & (out != start))
            row[way] = {
                "wins": int(stats.wins(z).sum()),
                "matched": tally(hits[-1]),
                "added": tally(extras[-1]),
                "ties": tally(out < 0),
            }
        hit = both[k] = hits[0] & hits[1]
        add = extra[k] = extras[0] | extras[1]
        utilities[k] = stats.count(hit) - stats.count(add)
        rows[k] = dict(row, matched=tally(hit), added=tally(add))
    tests = {i + "-" + j: sign(utilities[i] - utilities[j]) for i, j in COMPARE}
    changes = {
        i + "-" + j: [
            int((both[i] & ~both[j]).sum()),
            int((~both[i] & both[j]).sum()),
            int((extra[i] & ~extra[j]).sum()),
            int((~extra[i] & extra[j]).sum()),
        ]
        for i, j in EDITS
    }
    return {
        "moves": tally(move),
        "rows": rows,
        "tests": tests,
        "changes": changes,
    }, move


def run(root):
    y, audit = verifier.collect(root, p, tag="entrysplit", num=806, rotations=48)
    draws = base.resample_counts(stats.old.draws(p))
    cells = {}
    moves = []
    for c, batch in enumerate(y, 1):
        bank = dict(zip(p.ARMS, batch, strict=True))
        for bg, (a, b) in p.PAIRS.items():
            left, right = bank[a], bank[b]
            f, r = ({k: bank[k + "." + s] for k in p.MODES} for s in (a, b))
            behavior, m = choices(left, right, f, r)
            moves.append(m)
            cells[str(c) + bg] = {
                "eligibility": [base.eligibility([z]) for z in (left, right)],
                "choices": behavior,
                "metrics": {
                    label: gaps(left, right, f, r, draws, j)
                    for j, label in ((1, "near"), (2, "far"))
                },
            }
    all_metrics = [m for b in cells.values() for m in b["metrics"].values()]
    behavioral = [b["choices"] for b in cells.values()]
    n = sum(len(c["tests"]) for c in behavioral) + sum(
        len(m["tests"])
        + sum(
            len(m[w]["increments"]) + sum(map(len, m[w]["tests"].values()))
            for w in WAYS
        )
        for m in all_metrics
    )
    check(n == 944 and n < p.FAMILY, "test coverage")
    ok = all(e["eligible"] for row in cells.values() for e in row["eligibility"])
    observed = tally(np.stack(moves, axis=-1))
    exact = [
        k
        for k in p.MODES
        if observed[0]
        and all(
            row["rows"][k]["matched"] == row["moves"]
            and row["rows"][k]["added"][0] == 0
            for row in behavioral
        )
    ]
    passed = [
        k
        for k in FOCUS
        if ok
        and all(
            m["tests"][k]["pass"] and all(k in m[w]["passed"] for w in WAYS)
            for m in all_metrics
        )
    ]
    gains = [
        key
        for key in all_metrics[0]["forward"]["increments"]
        if ok
        and all(m[w]["increments"][key]["pass"] for w in WAYS for m in all_metrics)
    ]
    wins = [
        key
        for key in behavioral[0]["tests"]
        if ok and all(row["tests"][key]["pass"] for row in behavioral)
    ]
    check(
        audit["suffixComparisons"] == 24576 and ("m31" in exact or not observed[0]),
        "complete transfer",
    )
    return {
        "spec": p.spec(),
        "cells": cells,
        "tests": n,
        "eligible": ok,
        "confirmed": passed,
        "increments": gains,
        "choices": wins,
        "exact": exact,
        "changes": observed,
        **audit,
    }


if __name__ == "__main__":
    doc = run(p.ROOT)
    stats.write(p.ROOT / "pivot-entrysplit.json", doc)
    print(
        {
            k: v
            for k, v in doc.items()
            if k
            in (
                "tests",
                "eligible",
                "confirmed",
                "increments",
                "choices",
                "exact",
                "changes",
                "normRange",
            )
        }
    )
