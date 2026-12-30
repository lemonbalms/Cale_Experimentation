"""Rebuild all held-out tests, gates and descriptive intervals."""

import json

import numpy as np

from experiments.cale import pivot_juniper as p
from experiments.cale import pivot_juniper_data as data
from experiments.cale import pivot_juniper_effects as e
from experiments.cale import pivot_juniper_order as order
from experiments.cale import pivot_oak_report as oak
from experiments.cale.causal_stats import check


def descriptive(trials, arm):
    """Post hoc sign co-occurrence on the same stem, without a new significance test."""
    scores = {}
    for key in p.PICKS:
        signed = np.stack(
            [
                [
                    [sign * v[key + "." + step] for step in ("open", "remove")]
                    for v in trials[arm + "." + cue]
                ]
                for cue, sign in (("first", 1), ("last", -1))
            ]
        )
        check(signed.shape == (2, 4, 2, 96), "matched support")
        correct = signed > 0
        scores[key] = {
            "by_cue_step": correct.sum(axis=(1, 3)).tolist(),
            "all_16": int(correct.all(axis=(0, 1, 2)).sum()),
        }
    # Only the observed two-element intersection licenses the sum comparison.
    deviation = {}
    for cue in ("first", "last"):
        deviation[cue] = {
            step: float(
                np.mean(
                    [
                        v["overlap." + step] - v["first." + step] - v["last." + step]
                        for v in trials[arm + "." + cue]
                    ]
                )
            )
            for step in ("open", "remove")
        }
    return {"signed": scores, "pair_minus_singles": deviation}


def main(root=p.ROOT):
    jobs, meta = data.load(root)
    frames, cohorts, trials = {}, {}, {}
    for i in range(8, 16, 2):
        pair = [data.confirm(jobs, j) for j in (i, i + 1)]
        preserved, base = oak.preservation(pair)
        origin = {
            k: float(abs(oak.loss(pair[1], k, "drop")[:, 1]).mean()) for k in p.SWAPS
        }
        for j, f in enumerate(pair):
            name = ".".join(p.FRAMES[i - 8 + j])
            result = {
                "eligibility": f["eligibility"],
                "preserved": preserved,
                "baseline": base[j],
                "input": f["input"],
                "origin_mae": origin,
                "arms": {},
            }
            for path in p.PATHS:
                for k in p.SWAPS:
                    valid = (
                        meta["geometry"]["matched"]
                        and preserved
                        and origin[k] <= 0.5
                        and all(
                            q["eligibility"]["eligible"]
                            and q["input"][k]["group"]["matched"]
                            for q in pair
                        )
                    )
                    stat, trial = e.evaluate(f["channels"][path], k, valid)
                    arm = k + "." + path
                    result["arms"][arm] = stat
                    key = arm + "." + p.FRAMES[j][-1]
                    cohorts.setdefault(key, []).append(stat)
                    trials.setdefault(key, []).append(trial)
            frames[name] = result
    passed = {k: e.decisions(v) for k, v in cohorts.items()}
    joint = {
        arm: e.joint({cue: passed[arm + "." + cue] for cue in ("first", "last")})
        for arm in result["arms"]
    }
    matched = order.analyze(jobs)
    sets = meta["selection"]["sets"]
    check(sorted(sets["first"] + sets["last"]) == sets["overlap"], "pair identity")
    n = oak.tally(frames)
    m = sum(len(dirs) for cols in matched["tests"].values() for dirs in cols.values())
    check(
        len(cohorts) == 8 and n == 19712 and m == 624 and n + m <= p.FAMILY,
        "family bound",
    )
    return {
        **meta,
        "cells": p.CELLS,
        "count": n + m,
        "frames": frames,
        "passed": passed,
        "joint": joint,
        "posthoc": {arm: descriptive(trials, arm) for arm in joint},
        "intervals": {key: e.intervals(x) for key, x in trials.items()},
        "order": matched,
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
