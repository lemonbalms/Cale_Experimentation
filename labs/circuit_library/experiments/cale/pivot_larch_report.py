"""Reconstruct edge crossings and enforce separate four-wording decisions."""

import json

import numpy as np

from experiments.cale import pivot_larch as p
from experiments.cale import pivot_larch_data as data
from experiments.cale import pivot_larch_effects as e
from experiments.cale import pivot_oak_report as oak
from experiments.cale.causal_stats import check


def decisions(arms):
    check(len(arms) == 4, "independent wording gates")

    def all_four(k):
        return {
            direction: all(a["verdict"][k][direction] for a in arms)
            for direction in arms[0]["verdict"][k]
        }

    passed = {k: all_four(k) for k in arms[0]["verdict"]}
    routes = {}
    for r in ("direct", "attention", "value", "gain"):
        required = [
            f"z{z}.{k}" for z in (0, 3) for k in ("total", r + ".alone", r + ".last")
        ]
        routes[r] = all(passed[key]["positive"] for key in required)
        rival = "direct.attention" if r in ("direct", "attention") else "value.gain"
        side = "positive" if r in ("direct", "value") else "negative"
        routes[r + ".dominant"] = routes[r] and all(
            passed[f"z{z}.{rival}"][side] for z in (0, 3)
        )
        if r in ("direct", "attention"):
            routes[r + ".downstream"] = (
                routes[r]
                and passed[f"z0.{r}.alone"]["down.positive"]
                and passed["z0.total"]["down.positive"]
            )
    return {"routes": routes, "tests_passed": passed}


def uncertainty(a):
    # Each draw keeps all wordings and both bases together on the same 96 stems.
    wanted = ["carry", "skip0", "clamp", "through404"]
    for z in (0, 3):
        wanted.extend(
            f"z{z}." + q
            for q in (
                "total",
                "direct.alone",
                "direct.last",
                "attention.alone",
                "attention.last",
                "direct.attention",
                "value.alone",
                "gain.alone",
            )
        )
        wanted.extend(f"z{z}.q3." + q for q in p.EXPERT)
    means = np.stack([[row[name] for name in wanted] for row in a]).mean(0)
    rng = np.random.default_rng(4612026)
    counts = rng.multinomial(96, np.full(96, 1 / 96), size=10000)
    draws = (counts @ means.T) / 96
    intervals = np.quantile(draws, [0.025, 0.975], axis=0)
    return {
        name: [float(means[i].mean()), *intervals[:, i].tolist()]
        for i, name in enumerate(wanted)
    }


def main(root=p.ROOT):
    jobs, meta = data.load(root)
    frames = {}
    cohorts = {}
    trials = {}
    for i in range(0, 24, 2):
        group = p.GROUPS[i // 8]
        first, last = (data.align(jobs, j) for j in (i, i + 1))
        preserved, base = oak.preservation([first, last])
        matched = (
            meta["geometry"]["matched"]
            and preserved
            and all(z["eligibility"]["eligible"] for z in (first, last))
        )
        for j, f in enumerate((first, last)):
            name = ".".join((group, *p.FRAMES[i % 8 + j]))
            result = {
                "eligible": f["eligibility"],
                "baseline": base[j],
                "inputs": f["input"],
                "preserved": preserved,
                "arms": {},
            }
            for k in p.SWAPS:
                valid = matched and all(
                    z["input"][k]["group"]["matched"] for z in (first, last)
                )
                stat = e.evaluate(f, k, valid)
                result["arms"][k] = stat
                key = ".".join((group, p.FRAMES[j][-1], k))
                cohorts.setdefault(key, []).append(stat)

                def loss(q, f=f, k=k):
                    return oak.loss(f, k, q)[..., None]

                y = e.prior.impact(f["edges"][k]["scores"])[..., :1]
                arr, scales, _, _ = e.effects(y, loss("drop"), loss("live"))
                trials.setdefault(key, []).append(
                    {q: x[:, 1, 0] / scales.get(q, 1) for q, x in arr.items()}
                )
            frames[name] = result
    count = oak.tally(frames)
    check(
        count == 32256 <= p.FAMILY and len(frames) == 24 and len(cohorts) == 12,
        "family bound",
    )
    return {
        **meta,
        "cells": data.NAMES,
        "count": count,
        "frames": frames,
        "decisions": {k: decisions(v) for k, v in cohorts.items()},
        "intervals": {k: uncertainty(v) for k, v in trials.items()},
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
