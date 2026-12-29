"""Cross-validate induced transfers against direct transplants of the natural pair."""

import numpy as np

from experiments.cale import causal_flow as p
from experiments.cale import causal_suffix_report as prior
from experiments.cale.causal_stats import check

FROZEN = "5a74317211d324e8eb427e3503a4b67798603eff6b1ecaf72bbc8ee7db4d6ca1"
EDITS = ("source", "relay", "cut", "natural")
ENDINGS = p.screen.screen.ENDINGS


def variants(rows, scores, e, k, left, s):
    batch = prior.group(rows, "original", e, left, k, s)
    metrics = {a: prior.endpoints(batch, z) for a, z in scores.items()}
    sign = 1 - 2 * s
    shift = {a: sign * (v[0] - metrics["base"][0]) for a, v in metrics.items()}
    wins = {a: (v[1], v[2]) for a, v in metrics.items()}
    return shift, wins


def effects(shifts, edit):
    if edit == "cut":
        return (
            shifts["send"] - shifts["cut"],
            *[shifts["send"] - shifts["cut_" + k] for k in ("a", "b")],
        )
    return (
        shifts["send" if edit == "source" else edit],
        *[shifts[edit + "_" + k] for k in ("a", "b")],
    )


def contrasts(r, l):
    result = {}
    for key in EDITS:
        x, a, b = effects(r, key)
        z = effects(l, key)[0]
        result[key] = prior.tests(
            {
                "effect": x,
                "net_a": x - abs(a),
                "net_b": x - abs(b),
                "interaction": x - z,
            },
            2,
        )
        result[key]["left"] = prior.prior.joint.interval(z, 2)
    return result


def numbers(mask):
    return (np.flatnonzero(mask) + 1).tolist()


def strict_pair(wins):
    def match(arm, flipped):
        # 에서 must start on the mirror and 부터 on the gold.
        return wins[0][arm][int(not flipped)] & wins[1][arm][int(flipped)]

    original = match("base", False)
    sent = original & match("send", True)
    via = sent & match("relay", True)
    back = via & match("cut", False) & match("recover", True)
    direct = back & match("natural", True)
    final = direct.copy()
    controls = {}
    for k in p.CONTROLS:
        ok = match(k, k.startswith("cut_"))
        controls[k] = int((direct & ~ok).sum())
        final &= ok
    stages = (original, sent, via, back, direct, final)
    return {
        "counts": [int(v.sum()) for v in stages],
        "failed_controls": controls,
        "lists": numbers(final),
    }


def intersection(pairs):
    common = set.intersection(*(set(d["lists"]) for d in pairs))
    return {
        "lists": sorted(common),
        "both_panels": any(x <= 24 for x in common) and any(x > 24 for x in common),
    }


def report(out, module=p, frozen=FROZEN):
    rows, scores, meta = prior.read(out, module, frozen, p.CONTROLS)
    check(scores["send"] == scores["recover"], "bad recovery")
    native = prior.native(rows, scores["base"], "original")
    views = {}
    passed = {}
    for k in (1, 4):
        path = True
        behavior = True
        for e, ending in enumerate(ENDINGS):
            behavior &= native[ending]["ranks"][str(k)]["passes"]
            cells = []
            w = [[], []]
            for s in range(2):
                (r, wr), (l, wl) = [
                    variants(rows, scores, e, k, left, s) for left in (False, True)
                ]
                tests = contrasts(r, l)
                path &= all(t["passes"] for t in tests.values())
                for i, v in enumerate((wr, wl)):
                    w[i].append(v)
                cells.append(
                    {
                        "receiving": p.screen.SUFFIXES[s],
                        "effects": tests,
                        "right": {
                            name: [int(x.sum()), int(y.sum())]
                            for name, (x, y) in wr.items()
                        },
                        "left": {
                            name: [int(x.sum()), int(y.sum())]
                            for name, (x, y) in wl.items()
                        },
                    }
                )
            views[ending + str(k)] = {
                "cells": cells,
                "right": strict_pair(w[0]),
                "left": strict_pair(w[1]),
            }
        passed[str(k)] = {
            "behavior": behavior,
            "path": path,
            "joint": behavior and path,
        }
    common = {
        side: {
            label: intersection(
                [
                    v[side]
                    for name, v in views.items()
                    if label == "all" or name.endswith(label)
                ]
            )
            for label in ("1", "4", "all")
        }
        for side in ("right", "left")
    }
    return meta | {
        "native": native,
        "views": views,
        "rank_support": passed,
        "score_pass": native["passes"] and all(v["path"] for v in passed.values()),
        "common": common,
    }


if __name__ == "__main__":
    prior.prior.common.project.main(p.NAME, report)
