"""Report every fixed-truth minimal pair with a paired directional comparison."""

import numpy as np

from experiments.cale import causal_compass_report as prior
from experiments.cale import causal_suffix as p
from experiments.cale.causal_stats import check

FROZEN = "5fe1bc18c5eaa10d5ef0151f82b97239e83c8911a3004b19ca3558d194c2c513"
tests = prior.joint.tests
GAP = prior.common.mirror.metric
WIN = prior.common.seam.winners


def read(out, module, frozen, errors=()):
    rows, scores, logs, meta = prior.read(out, module, frozen, errors)
    index = {r["id"]: r for r in rows}
    for d in logs:
        group = [index[k] for k in d["ids"]]
        at = [26 + int(r["form"] == "edge") for r in group[::8]]
        check(d["particle"] == at, "wrong particle site")
        for j, r in enumerate(group):
            other = group[j ^ 4]
            check(
                r["suffix"] == (j // 4) % 2
                and r["question"].replace(
                    p.SUFFIXES[r["suffix"]] + " ", p.SUFFIXES[other["suffix"]] + " "
                )
                == other["question"]
                and all(
                    r[k] == other[k]
                    for k in (
                        "style",
                        "form",
                        "left",
                        "k",
                        "gold",
                        "mirror",
                        "list",
                        "options",
                        "block",
                    )
                ),
                "nonminimal pair",
            )
    return rows, scores, meta


def endpoints(rows, score):
    gap = GAP(rows, score)
    hit, mirror = WIN(rows, score)
    z = np.asarray([score[r["id"]] for r in rows])
    strict = (z == z.max(1, keepdims=True)).sum(1) == 1
    top = np.where(strict, z.argmax(1), -1)
    return gap, hit, mirror, top


def group(rows, form, e, left, k, s):
    sel = [
        r
        for r in rows
        if (r["form"], r["style"], r["left"], r["k"], r["suffix"])
        == (form, e * 2, left, k, s)
    ]
    check([r["block"] for r in sel] == list(range(48)), "mismatched blocks")
    return sel


def compare(rows, score, form, e):
    view = {}
    pairs = {}
    gains = {}
    patterns = {}
    for left, side in enumerate(("right", "left")):
        wins = []
        flips = []
        for k in (1, 4):
            a, b = (
                endpoints(group(rows, form, e, bool(left), k, s), score)
                for s in range(2)
            )
            hits = np.stack([a[1], b[1]])
            wins.append(hits)
            flips.append(np.stack([a[2], b[2]]))
            delta = {"margin": b[0] - a[0], "accuracy": b[1].astype(float) - a[1]}
            gains[side, k] = delta
            view[f"{side}{k}"] = {
                "correct": hits.sum(1).tolist(),
                "margin": [float(x[0].mean()) for x in (a, b)],
                "mirror": [int(x[2].sum()) for x in (a, b)],
                "ties": [int((x[3] < 0).sum()) for x in (a, b)],
                "changed": int(((a[3] != b[3]) & (a[3] >= 0) & (b[3] >= 0)).sum()),
                "fixed": int((~a[1] & b[1]).sum()),
                "lost": int((a[1] & ~b[1]).sum()),
                "opposite_to_gold": int((a[2] & b[1]).sum()),
                "gold_to_opposite": int((a[1] & b[2]).sum()),
                "delta": tests(delta, 2),
            }
        pairs[side] = wins[0] & wins[1]
        patterns[side] = flips[0] & flips[1]
    by_rank = {}
    for k in (1, 4):
        r, l = gains["right", k], gains["left", k]
        by_rank[str(k)] = tests(
            r | {"interaction_" + metric: v - l[metric] for metric, v in r.items()}, 2
        )
    v = pairs["right"]
    joint = prior.joint.interval(v[1].astype(float) - v[0], 2)
    return {
        "cells": view,
        "ranks": by_rank,
        "both": {k: a.sum(1).tolist() for k, a in pairs.items()},
        "four": (v & pairs["left"]).sum(1).tolist(),
        "left_count": (patterns["right"] & pairs["left"]).sum(1).tolist(),
        "joint": joint,
        "passes": joint["passes"] and all(d["passes"] for d in by_rank.values()),
    }


def native(rows, score, form):
    d = {name: compare(rows, score, form, i) for i, name in enumerate(p.screen.ENDINGS)}
    return d | {"passes": all(v["passes"] for v in d.values())}


def report(out):
    rows, scores, meta = read(out, p, FROZEN)
    return meta | {"forms": {f: native(rows, scores["base"], f) for f in p.FORMS}}


if __name__ == "__main__":
    prior.common.project.main(p.NAME, report)
