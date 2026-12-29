"""Test the two directions and their counterfactuals without selecting individual prompts."""

import numpy as np

from experiments.cale import causal_beforeadd as p
from experiments.cale import causal_phrases_report as base
from experiments.cale import lab_plan, preflight
from experiments.cale import write_contrasts as stats
from experiments.cale.causal_stats import check

FROZEN = "da938598071f51b7ba367f7efd330d2d75316afd3cb6f2239c3c5570e229651d"
COMPARISONS = {k: (k, "base") for k in p.EDITS} | {
    "pre_over_write": ("pre", "write"),
    "all_over_write": ("all", "write"),
    "all_over_pre": ("all", "pre"),
}


def test_metrics(data, j):
    values = []
    keys = []

    def push(label, x):
        keys.append(label)
        values.append(x)

    native = data["base"][:, j]
    for e in range(2):
        push(("base", e), native[:, e, 1] - native[:, e, 0])
        for k, (a, b) in COMPARISONS.items():
            for s in (0, 1):

                def shift(tag, a=a, b=b, e=e, s=s):
                    x = data[a + tag][:, j, e, s]
                    y = data[b + tag if b != "base" else b][:, j, e, s]
                    return (x - y) * (1 - 2 * s)

                impact = shift("")
                push((k, e, s, 0), impact)
                for r in (1, 2):
                    push((k, e, s, r), impact - abs(shift("_rot" + str(r))))
    t = dict(zip(keys, stats.intervals(np.stack(values, axis=1)), strict=True))
    passed_native = all(t["base", e]["passes"] for e in (0, 1))
    contrasts = {}
    for k in COMPARISONS:
        cells = [
            [[t[k, e, s, r] for r in range(3)] for s in range(2)] for e in range(2)
        ]
        contrasts[k] = {
            "cells": cells,
            "passes": passed_native
            and all(x["passes"] for v in cells for q in v for x in q),
        }
    return {"native": [t["base", e] for e in (0, 1)], "contrasts": contrasts}


def summarize(w, delta):
    exchange = base.describe(w, p.EDITS)
    metrics = {
        "score": delta,
        "winner": {k: (x == 3).astype(float) - (x == 0) for k, x in w.items()},
    }
    native = base.select(w["base"], frame_ids=range(2))["frames"]
    tests = []
    for j in (0, 1):
        t = {key: test_metrics(x, j) for key, x in metrics.items()}
        joint = {
            k: all(item["contrasts"][k]["passes"] for item in t.values())
            for k in COMPARISONS
        }
        strict = {
            k: joint[k] and min(exchange[k]["strict"]["both"][j]) > 0 for k in p.EDITS
        }
        tests.append({"effects": t, "both": joint, "strict": strict})
    return {"native": native, "exchange": exchange, "tests": tests}


def report(out, module=p, frozen=FROZEN):
    parent = preflight.read(out.parent / p.old.NAME / "report.json")
    check(
        lab_plan.digest(parent) == p.PARENT
        and parent["native"]["selected"] == p.FRAMES[1],
        "discovery",
    )
    rows, z, edits = base.raw(out, module, frozen)
    delta, w = base.values(rows, z, p.FRAMES)
    return {
        "rules": frozen,
        "scores": lab_plan.digest(z),
        "edits": edits,
        "positions": {
            k: np.stack([(v == i).sum(0) for i in range(5)], axis=-1).tolist()
            for k, v in w.items()
        },
        "gap": {k: v.mean(0).tolist() for k, v in delta.items()},
        **summarize(w, delta),
    }


if __name__ == "__main__":
    base.prior.grid.p.basis.prior.cli.main(p.NAME, report)
