"""Audit actual projection displacements, live outputs, and matched controls."""

import json

import numpy as np

from experiments.cale import pivot_hinge as p
from experiments.cale import pivot_ruler_report as prev
from experiments.cale import trio_stats
from experiments.cale.causal_stats import check

r = prev.r
METRICS = ("loss", "cue", "diff", "gap", "clean", "lead")


def matched(geometry):
    check(set(geometry) == {"plus", "minus"}, "controls")
    v = r.numbers(list(geometry.values()), (2, 2))
    check((v[:, 0] > 0).all() and np.abs(v[:, 1]).max() <= 1 + 1e-7, "geometry")
    return bool(max(abs(v[:, 0] - 1).max(), abs(v[:, 1]).max()) <= 0.05)


def matrix(patch):
    check(
        all(
            set(patch[key]) == set(p.EDITS)
            for key in ("hashes", "rank", "changed", "axis_norm")
        ),
        "edits",
    )
    check(
        len(set(patch["hashes"].values())) == 6
        and all(r.digest(v) for v in patch["hashes"].values()),
        "six weights",
    )
    for key, upper in (("rank", 128), ("changed", 2048 * 128)):
        check(
            patch[key]["native"] == 0
            and all(
                type(patch[key][k]) is int and 0 < patch[key][k] <= upper
                for k in p.EDITS[1:]
            ),
            "patch size",
        )
    v = patch["axis_norm"]
    check(
        v["native"] > 0
        and v["all"] == 0
        and v["remove"] < 0.05 * v["native"]
        and abs(v["only"] / v["native"] - 1) < 0.05,
        "plane",
    )
    return matched(patch["geometry"])


def validate(row, i):
    x = r.numbers(row["projection"], (32, 2))
    check((x >= 0).all() and (x[:, 1] <= x[:, 0] + 1e-10).all(), "captured energy")
    check(set(row["geometry"]) == set(p.MODES), "modes")
    for g in row["geometry"].values():
        matched(g)
    scores = row["scores"]
    check(
        set(scores)
        == {f"{a}.{b}.{c}" for a in p.SCOPES for b in p.EDITS for c in p.MODES},
        "complete treatments",
    )
    for rec in scores.values():
        r.screen.validate(rec)
    for k in p.SCOPES:
        check(scores[k + ".all.clean"] == scores[k + ".all.swap"], "no pathway")
    for k in p.MODES:
        check(scores["last.native." + k] == scores["full.native." + k], "same baseline")


def collect(jobs, i, plan=p):
    group = plan.PANELS[i // 8]
    rows = plan.pairs()[(i // 8) * 96 : (1 + i // 8) * 96]
    batches = [j[i] for j in jobs]
    scores = {
        k: prev.measure([a["scores"][k] for a in batches], rows, i % 2 == 0, group)
        for k in batches[0]["scores"]
    }
    q = prev.order([np.array(a["projection"]) for a in batches])
    check(q[:, 0].sum() > 0, "nonzero signal")
    dose = [a["geometry"] for a in batches]
    return {
        "baseline": prev.cube.prev.prev.eligibility(scores["full.native.clean"]),
        "scores": prev.DESC(scores, group),
        "geometry": dose,
        "matched": all(matched(v) for x in dose for v in x.values()),
        "energy": float(q[:, 1].sum() / q[:, 0].sum()),
    }, scores


def outcome(pair, metric, index):
    def one(k):
        q = {"cue": "loss", "gap": "diff"}.get(metric, metric)
        x = prev.values(pair[1], k, q, index)
        if metric in ("cue", "gap"):
            x = x - prev.values(pair[0], k, q, index)
        return x

    return {scope: {k: one(scope + "." + k) for k in p.EDITS} for scope in p.SCOPES}


def contrasts(y, control):
    out = {}

    def test(name, x):
        for tag, s in prev.cube.SIGNS:
            out[name + "." + tag] = s * x

    def eq(name, x):
        for tag, s in prev.cube.SIGNS:
            out[name + "." + tag] = 0.05 + s * x

    drops = {}
    for scope, arm in y.items():
        n = arm["native"]
        d = n - arm["remove"]
        drops[scope] = d
        vals = {
            "native": n,
            "remove": d,
            "all": n - arm["all"],
            "only": n - arm["only"],
            "plus": arm["plus"] - arm["remove"],
            "minus": arm["minus"] - arm["remove"],
            "keep": arm["only"] - arm["all"],
            "retained": arm["only"] - 0.8 * n,
            "residual": 0.2 * n - arm["remove"],
        }
        if control is not None:
            z = control[scope]
            vals["selective"] = d - (z["native"] - z["remove"])
        for label, x in vals.items():
            test(scope + "." + label, x)
        eq(scope + ".eq.only", arm["only"] - n)
        eq(scope + ".eq.remove", arm["remove"])
    test("scope", drops["full"] - drops["last"])
    return out


def decide(tests, scope, valid, ac):
    def passes(metrics, keys):
        return all(tests[f"{q}.{scope}.{k}"]["pass"] for q in metrics for k in keys)

    def up(metrics, keys):
        return passes(metrics, [k + ".pos" for k in keys])

    primary = ("loss", "cue")
    changed = ["remove", "plus", "minus"]
    effect = valid and up(primary, ["native", *changed])
    return {
        "effect": effect,
        "clean": valid and up(("diff", "gap"), changed),
        "relative": effect and up(primary, ["keep", "retained", "residual"]),
        "equivalent": effect
        and passes(
            primary,
            [
                "eq." + k + "." + tag
                for k in ("remove", "only")
                for tag, _ in prev.cube.SIGNS
            ],
        ),
        "selective": effect and ac and up(primary, ["selective"]),
    }


def analyze(data, group, frame, index, weight):
    def rows(i):
        return [data[8 * i + frame + j][1] for j in range(2)]

    def check_frame(i, k):
        return [data[8 * i + 4 * (frame // 4) + j][0][k] for j in range(4)]

    def eligible(i):
        return all(x["eligible"] for x in check_frame(i, "baseline"))

    pair = rows(group)
    comparisons = {}
    means = {}
    for metric in METRICS:
        y = outcome(pair, metric, index)
        control = outcome(rows(2), metric, index) if group < 2 else None
        means[metric] = {
            s: {k: float(x.mean()) for k, x in z.items()} for s, z in y.items()
        }
        for k, x in contrasts(y, control).items():
            comparisons[metric + "." + k + ".margin"] = (x, 0)
    strict = {}
    for cue, scores in zip(("first", "last"), pair, strict=True):
        for scope in p.SCOPES:
            base = scores[scope + ".native.clean"]["lead"][:, index] > 0
            for k in p.EDITS[1:]:
                wins = scores[scope + "." + k + ".clean"]["lead"][:, index] > 0
                for tag, stat in prev.sign_tests(base, wins, family=p.FAMILY).items():
                    strict[f"{cue}.{scope}.{k}.{tag}"] = stat
    tests = {
        k.removesuffix(".margin"): v
        for k, v in trio_stats.evaluate(comparisons, family=p.FAMILY).items()
    }
    valid = weight and eligible(group) and all(check_frame(group, "matched"))
    ac = group < 2 and eligible(2) and all(check_frame(2, "matched"))
    return {
        "means": means,
        "tests": tests,
        "strict": strict,
        "eligible": eligible(group),
        "valid": valid,
        "verdict": {k: decide(tests, k, valid, ac) for k in p.SCOPES},
    }


def main(root=p.ROOT):
    jobs, hashes, fold = prev.load(root, p, "hinge", 404, "ruler", validate)
    patches = [
        json.loads((root / f"pivot-404/hinge-{i}.json").read_text())["patch"]
        for i in range(3)
    ]
    check(patches[0] == patches[1] == patches[2], "common intervention")
    ok = matrix(patches[0])
    data = [collect(jobs, i) for i in range(24)]
    frames = {
        panel + "." + ".".join(frame): data[8 * i + j][0]
        for i, panel in enumerate(p.PANELS)
        for j, frame in enumerate(p.FRAMES)
    }
    cells = {
        panel + "." + ".".join(p.FRAMES[j][:2]) + "." + letter: analyze(
            data, i, j, t, ok
        )
        for i, panel in enumerate(p.PANELS)
        for j in range(0, 8, 2)
        for t, letter in enumerate(panel)
    }
    count = sum(len(v[k]) for v in cells.values() for k in ("tests", "strict"))
    check(count == 7968 <= p.FAMILY, "test budget")
    return {
        "spec": p.spec(),
        "hashes": hashes,
        "fold": fold,
        "count": count,
        "patch": patches[0],
        "frames": frames,
        "cells": cells,
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
