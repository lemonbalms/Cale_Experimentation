"""Quantify unscheduled reruns shared by the two tasks, grouped by job and boundary."""

import json

import numpy as np

from experiments.cale import single_data as d
from experiments.cale import single_plan as p
from experiments.cale.causal_stats import check
from experiments.cale.tandem_report import WIN


def study(root, g):
    a, b = [d.reference(root, s) for s in p.COHORTS[g]]
    rows = a[0] + b[0]
    scores = np.concatenate([a[1], b[1]])
    seen = {}
    pairs = []
    for i, r in enumerate(rows):
        key = (r["question"], tuple(r["options"]), r["letters"], r["mask"])
        if key in seen:
            j = seen[key]
            check(
                r["role"] == "failure"
                and rows[j]["role"] == "path"
                and rows[j]["block"] == r["block"]
                and i // (48 * p.ROWS) == j // (48 * p.ROWS),
                "nonmatched repeat",
            )
            pairs.append((j, i))
        seen[key] = i
    ix, iy = np.array(pairs).T
    left, right = scores[ix], scores[iy]
    x, y = WIN(left), WIN(right)
    which = np.array([rows[j]["mask"] for j in iy])
    check(len(pairs) == 768 and set(which.tolist()) == {0, 1, 2}, "repeats")

    def summary(take):
        step = np.abs(left[take] - right[take])
        return {
            "n": int(take.sum()),
            "changed_scores": int((step > 0).any(1).sum()),
            "changed_winner": int((x[take] != y[take]).sum()),
            "unique_switch": int(
                ((x[take] != y[take]) & (x[take] != 4) & (y[take] != 4)).sum()
            ),
            "median_score_delta": float(np.median(step)),
            "max_score_delta": float(step.max()),
        }

    return {
        "files": a[2] + b[2],
        "all": summary(which >= 0),
        "mask": {str(i): summary(which == i) for i in (0, 1, 2)},
        "changed": [
            [rows[j]["id"], rows[k]["id"]] for j, k in np.asarray(pairs)[x != y]
        ],
    }


def report(root=p.ROOT):
    return {g: study(root, g) for g in p.COHORTS}


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
