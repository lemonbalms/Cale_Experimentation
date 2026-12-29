"""Descriptive 2x2 decomposition. Keep the slot/order interaction distinct from the main effects."""

import json

import numpy as np

from experiments.cale import lab_plan, preflight
from experiments.cale import single_data as d
from experiments.cale import single_plan as p
from experiments.cale.causal_stats import check

DESIGN = {
    "timing": "Descriptive follow-up after integrity checks on 214a. Does not amend the 214 or 215 tests. Derived from the same measured choices.",
    "unit": "Within one list and unordered front pair, vary the requested number's slot (first vs second) and initial letter order (ascending vs descending). Slot rows change the order of the two front numbers. Others remain fixed. Average within the 94 original or within the four 95 forms.",
    "metrics": "L, LB minus L, LJ minus LR, and L plus first bracket minus L plus second bracket. Outcomes are new-letter margin against strongest rival and indicator of a unique new-letter win.",
    "sign": "Each difference compares the two positive cells to the two negative cells, divided by two. First vs second. Descending vs ascending. Original later alphabetic letter vs earlier letter (slot times order). The third contrast is also the two-factor interaction. It cannot decide identity, direction and familiarity independently.",
    "checks": "Recover the original four cells with max absolute error below 1e-10. Show each unordered pair over 32 lists per cohort, and the mean over both complementary pairs per list. Preserve ties as non-wins. No new significance or mediation tests.",
}
NAMES = ("first_slot", "descending", "later_initial")
COEFF = np.array([[[1, 1], [-1, -1]], [[-1, 1], [-1, 1]], [[-1, 1], [1, -1]]])


def separate(x):
    check(
        x.ndim == 3 and x.shape[1:] == (2, 2) and len(x) > 0 and np.isfinite(x).all(),
        "shape",
    )
    centre = x.mean((1, 2))
    shifts = (x[:, None] * COEFF).sum((2, 3)) / 2
    rebuilt = centre[:, None, None] + (shifts[:, :, None, None] * COEFF).sum(1) / 2
    err = float(abs(x - rebuilt).max())
    check(err < 1e-10, "failed identity")
    return {
        "n": len(x),
        "cells": x.mean(0).tolist(),
        "effects": dict(zip(NAMES, shifts.mean(0).tolist(), strict=True)),
        "max_error": err,
    }


def compute(rows, z):
    labels = d.labels(rows)
    keys = np.array([r["order"][:2] for r in rows]).reshape(d.SHAPE)
    check(np.all(keys == keys[:, :1, :, :1, :1]), "different pair")
    order = keys[:, 0, :, 0, 0]
    check(
        np.all(np.sign(labels - labels[..., ::-1]) == COEFF[2]), "invalid target rank"
    )
    target = labels[..., ::-1]
    result = {}
    for width, idx in (("94", slice(0, 1)), ("95", slice(1, None))):
        panel = {}
        for metric in ("choice", "margin"):

            def values(k, idx=idx, metric=metric):
                r = d.shared.strength(z[k], target)[metric][:, idx].mean(1)
                return (r + 1) / 2 if metric == "choice" else r

            v = {k: values(k) for k in ("l", "lj", "lr", "lb", "lu", "lv")}
            for name, raw in (
                ("L", v["l"]),
                ("LB-L", v["lb"] - v["l"]),
                ("LJ-LR", v["lj"] - v["lr"]),
                ("LU-LV", v["lu"] - v["lv"]),
            ):
                pair = {
                    k: separate(raw[order == k])
                    for k in sorted(set(order.ravel().tolist()))
                }
                check(
                    len(pair) == 6 and all(q["n"] == 32 for q in pair.values()),
                    "pair coverage",
                )
                panel[f"{metric}.{name}"] = {
                    "pooled": separate(raw.mean(1)),
                    "pairs": pair,
                }
        result[width] = panel
    return result


def report(root=p.ROOT):
    summary = preflight.read(root / "single-audit.json")
    out = {}
    for g, seeds in p.COHORTS.items():
        first, second = [d.half(root, s) for s in seeds]
        files = first[2] + second[2]
        check(files == summary["studies"][g]["files"], "trial mismatch")
        raw = np.concatenate([first[1], second[1]], axis=1).reshape(
            len(p.KEYS), *d.SHAPE, 4
        )
        by = dict(zip(p.KEYS, raw, strict=True))
        out[g] = {"files": lab_plan.digest(files)}
        for background, suffix in (("live", ""), ("fixed", ".fixed")):
            out[g][background] = compute(
                first[0] + second[0], {k: by[k + suffix] for k in p.ARMS}
            )
    return {"design": DESIGN, "cohorts": out}


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
