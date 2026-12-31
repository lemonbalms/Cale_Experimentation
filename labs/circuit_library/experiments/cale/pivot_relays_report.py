"""Compare site-level causal recovery, order-averaged interactions and fixed transfers."""

from math import comb

import numpy as np

from experiments.cale import pivot_initials_report as prior
from experiments.cale import pivot_relays_verify as v
from experiments.cale.causal_stats import check

p, stats = v.p, prior.stats
GAPS = {"U-C": (9, 10), "gold-U": (0, 9), "gold-near": (0, 1)}
TARGETS = {"word": "donor", "joint": "m3", "tail": "m15"}
SOURCES = ("far", "same")


def sign(x):
    r = stats.sign(x)
    r["pass"] = min(r["means"]) > 0 and r["p"] < 0.025 / p.FAMILY
    return r


def values(delta, den, draws):
    vals = np.stack(list(delta.values()))
    u = draws @ den
    check(den.sum() > 0 and (u > 0).all(), "nonzero denominator")
    ci = np.quantile((draws @ vals.T) / u[:, None], [0.025, 0.975], axis=0)
    r = vals.sum(1) / den.sum()
    return {
        key: {"value": float(r[i]), "interval": ci[:, i].tolist()}
        for i, key in enumerate(delta)
    }


def attribution(score):
    # Exact marginal average over the 4! group orders.
    y = np.array(
        [score["native"]["value"]] + [score[f"m{k}"]["value"] for k in range(1, 16)]
    )
    phi = []
    for bit in (1, 2, 4, 8):
        phi.append(
            float(
                sum(
                    (y[k | bit] - y[k]) / (4 * comb(3, k.bit_count()))
                    for k in range(16)
                    if not k & bit
                )
            )
        )
    check(abs(sum(phi) - y[15]) < 1e-8 and y[0] == 0, "Shapley efficiency")
    return {"phi": phi, "interaction": float(y[3] - y[1] - y[2])}


def outcome(tab, side):
    base = tab["native"][side]
    goal = tab["donor"][side]
    before = prior.identity(base) == 52
    out = {}
    for key, a in tab.items():
        changed = a[side]
        ids = prior.identity(changed)
        q = prior.choice(base, goal, changed)
        q.update(
            oldCorrect=int((before & stats.wins(changed)).sum()),
            oldTie=int((before & (ids < 0)).sum()),
        )
        out[key] = q
    return out


def hypotheses(g, t):
    def over(k):
        return 2 * g[k] - t

    out = {
        "jointOver": over("m3"),
        "jointUnder": -over("m3"),
        "withoutUnder": -over("~m3"),
        "lines": g["m3"] - g["m4"],
        "post": g["m3"] - g["m8"],
    }
    for i in (1, 2):
        a, b = f"m{i}", f"m{i ^ 3}"
        out.update(
            {
                a + "Over": over(a),
                a + "Greater": g[a] - g[b],
                a + "Missing": -over(f"m{i ^ 15}"),
            }
        )
    for src in SOURCES:
        x = src + "."
        mean, axis, rest = g[x + "mean"], g[x + "axis"], g[x + "rest"]
        out[x + "over"] = over(x + "mean")
        for k in ("negative", "rotation", "swap", "rest"):
            out[x + k] = mean - g[x + k]
        out[x + "axis"] = over(x + "axis")
        out[x + "control"] = axis - g[x + "rotation"]
        out[x + "remainder"] = t - 2 * rest
    return out


def measure(tab, goal, draws):
    target = tab[TARGETS[goal]]
    den = stats.count((tab["native"] - target) ** 2)
    red = {k: den - stats.count((z - target) ** 2) for k, z in tab.items()}
    scores = values(red, den, draws)
    contrasts = hypotheses(red, den)
    if goal == "joint":
        for i in (1, 2):
            contrasts[f"m{i}Missing"] = den - 2 * red[f"m{i ^ 3}"]
    tests = {k: sign(x) for k, x in contrasts.items()}
    return {
        "sse": float(den.sum()),
        "values": scores,
        "tests": tests,
        **attribution(scores),
    }


def verdict(metrics):
    out = {}
    for which in ("word", "joint", "tail"):

        def ok(names, gaps=("U-C", "gold-U"), target=which):
            return all(
                metrics[gap][target]["tests"][k]["pass"] for gap in gaps for k in names
            )

        if which == "word":
            for gap in GAPS:
                out["joint." + gap] = ok(
                    ["jointOver", "withoutUnder", "lines", "post"], [gap]
                )
            out["joint"] = out["joint.U-C"] and out["joint.gold-U"]
            out["selective"] = ok(["jointOver"], ["gold-U"]) and ok(
                ["jointUnder"], ["gold-near"]
            )
        if which != "word":
            for k in ("m1", "m2"):
                out[which + "." + k] = ok(
                    [k + suffix for suffix in ("Over", "Greater", "Missing")]
                )
        if which != "tail":
            for source in SOURCES:
                x = source + "."
                out[which + "." + x + "mean"] = ok(
                    [x + k for k in ("over", "negative", "rotation", "swap", "rest")]
                )
                out[which + "." + x + "axis"] = ok(
                    [x + k for k in ("axis", "control", "remainder")]
                )
    return out


def side(tab, s, draws):
    metrics = {}
    for gap, (a, b) in GAPS.items():
        scores = {k: x[s, ..., a] - x[s, ..., b] for k, x in tab.items()}
        metrics[gap] = {k: measure(scores, k, draws) for k in TARGETS}
    return {"metrics": metrics, "pass": verdict(metrics), "choices": outcome(tab, s)}


def cell(y, geom, draws):
    tab = dict(zip(p.ARMS, y.swapaxes(0, 1), strict=True))
    tab.update({"~" + k: tab[k][::-1] for k in p.SITES})
    tab["donor"] = tab["native"][::-1]
    scores = [side(tab, s, draws) for s in (0, 1)]
    elig = [prior.eligibility(z) for z in tab["native"]]
    eligible = all(x["pass"] for x in elig)
    passed = {
        k: eligible and all(s["pass"][k] for s in scores) for k in scores[0]["pass"]
    }
    geometry = {}
    for k, z in zip(SOURCES, geom, strict=True):
        d, amp, _ = np.moveaxis(z, -1, 0)
        geometry[k] = {
            "fraction": float((amp**2).sum() / d.sum()),
            "aligned": int((amp > 0).sum()),
        }
    return {
        "means": {
            k: (tab["native"][..., a] - tab["native"][..., b])
            .reshape(2, -1)
            .mean(1)
            .tolist()
            for k, (a, b) in GAPS.items()
        },
        "accuracy": elig,
        "eligible": eligible,
        "sides": scores,
        "geometry": geometry,
        "pass": passed,
    }


def run(root):
    y, geo, meta = v.load(root)
    check(
        y.shape == (8, 2, len(p.ARMS), 192, 2, 2, 13)
        and geo.shape == (8, 2, 192, 2, 2, 3),
        "axes",
    )
    draws = prior.common.resample_counts(stats.old.draws(p))
    cells = [cell(a, b, draws) for a, b in zip(y, geo, strict=True)]
    passed = {
        k: [i for i, r in enumerate(cells) if r["pass"][k]] for k in cells[0]["pass"]
    }
    tests = sum(
        len(goal["tests"])
        for r in cells
        for s in r["sides"]
        for m in s["metrics"].values()
        for goal in m.values()
    )
    check(tests == 3888 and tests < p.FAMILY, "family")
    return {
        "spec": p.spec(),
        "meta": meta,
        "cells": cells,
        "passed": passed,
        "tests": tests,
    }


if __name__ == "__main__":
    doc = run(p.ROOT)
    stats.write(p.ROOT / "pivot-relays.json", doc)
    print(doc["passed"])
