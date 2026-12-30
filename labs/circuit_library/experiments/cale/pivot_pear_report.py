"""Separate scalar dose, weight sensitivity and final mixer mediation."""

import json
from collections import defaultdict

import numpy as np

from experiments.cale import pivot_beech_effects as paired
from experiments.cale import pivot_pear as p
from experiments.cale import pivot_pear_data as data
from experiments.cale.causal_stats import check
from experiments.cale.pivot_elm_report import tally
from experiments.cale.pivot_palm_report import summarize


def mixer_effect(v, matrix, k, part):
    def score(s):
        return v[p.arm(matrix, k, s)]

    if part == "rms":
        return score("scale") - score("value")
    if part == "gate":
        return score("live") - score("scale")
    return score(part) - v[p.arm(matrix, p.start(k), "live")]


def delta(v, rotations, ctx, weight):
    x, controls, ok = {}, {}, {}
    for k, ref in p.DIRECT.items():
        x[k] = v[k] - v[ref]
        controls[k] = {s: rotations[k][s] - v[ref] for s in p.NULLS}
        ok[k] = ctx["controls"][k]["matched"]
        if k.startswith("edit_"):
            ok[k] &= weight["valid"]
        if k.endswith("_reverse"):
            ok[k] &= ctx["reflection"][k[:2]]["matched"]
    for k, (a, b) in p.DERIVED.items():
        x[k] = x[a] - x[b]
        controls[k] = {s: controls[a][s] - controls[b][s] for s in p.NULLS}
        ok[k] = ok[a] and ok[b]
    for name, (k, t) in p.LOSSES.items():
        a, b = p.arm("original", k, t), p.arm("edit", k, t)
        x[name] = x[a] - x[b]
        controls[name] = {s: x[a] - mixer_effect(v, s, k, t) for s in p.NULLS}
        ok[name] = ok[a] and ok[b] and weight["valid"]
    for matrix in ("original", "edit"):
        for k in p.FOCUS:
            check(
                np.allclose(
                    sum(x[p.arm(matrix, k, s)] for s in ("value", "rms", "gate")),
                    x[p.arm(matrix, k, "live")],
                    atol=1e-10,
                    rtol=0,
                ),
                "serial closure",
            )
    return x, controls, ok


def measure(v, rotations, ctx, weight):
    effects, controls, valid = delta(v, rotations, ctx, weight)
    tests = {
        k: {
            m: paired.contrasts(
                effects[k][:, j],
                {s: y[:, j] for s, y in controls[k].items()},
                ctx["baseline"]["eligible"] and valid[k],
                p.FAMILY,
            )
            for j, m in enumerate(p.METRICS)
        }
        for k in p.TESTS
    }
    series = {
        k + "." + m: z[:, j]
        for k, z in {
            "host": v["host"],
            "switch": v["switch"],
            "edit_host": v["edit_host_live"],
            "edit_switch": v["edit_switch_live"],
            **effects,
        }.items()
        for j, m in enumerate(p.METRICS)
    }
    behavior = {}
    for k, src in p.DIRECT.items():
        before, after = v[src][:, -1] > 0, v[k][:, -1] > 0
        behavior[k] = {
            "before": int(before.sum()),
            "after": int(after.sum()),
            "lost": int((before & ~after).sum()),
            "gained": int((after & ~before).sum()),
        }
    return {"comparisons": tests, "behavior": behavior}, series


def process(jobs, i, g, weight):
    truth, ctx, scalars = data.context(jobs, i, g)

    def read(*path):
        return data.read(jobs, i, "routes", g, *path)

    v = {k: read("scores", k) for k in sorted(data.NAMES)}
    turns = {k: {s: read("controls", k, s) for s in p.NULLS} for k in p.DIRECT}
    results = []
    for j in range(2):

        def metrics(rows, j=j):
            return {k: data.metrics(z[:, j], truth[:, j]) for k, z in rows.items()}

        results.append(
            measure(
                metrics(v), {k: metrics(rec) for k, rec in turns.items()}, ctx, weight
            )
        )
    return ctx, results, scalars


def coverage(records):
    z = {k: np.concatenate([v[k] for v in records]) for k in records[0]}
    a, b = z["switch"], z["host"]
    check(len(a) == 384, "four wordings")
    return {
        k: {
            "changed": int(np.count_nonzero(z[k] != z[p.start(k)])),
            "past_host": int(((z[k] - b) * (b - a) > 0).sum()),
            "past_switch": int(((z[k] - a) * (a - b) > 0).sum()),
            "equal_anchors": int((a == b).sum()),
            "step": float((z[k] - z[p.start(k)]).mean()),
        }
        for k in p.MOVES
    }


def replicated(panels):
    check(len(panels) == 2, "panels")
    return {
        m: {
            s: [k for k in p.TESTS if all(a[k][m][s] for a in panels)]
            for s in paired.DIRECTIONS
        }
        for m in p.METRICS
    }


def decision(r):
    def sign(m, k):
        return next((s for s in paired.DIRECTIONS if k in r[m][s]), None)

    return {
        k: sign("fixed", k)
        for k in p.TESTS
        if sign("fixed", k) and sign("fixed", k) == sign("margin", k)
    }


def main(root=p.ROOT):
    jobs, meta = data.load(root)
    groups, points, doses = (defaultdict(list) for _ in range(3))
    checks, frames = {}, {}
    for i in range(32):
        panel = p.PANELS[i // 8]
        frame = p.FRAMES[i % 8]
        for g in p.CHANNELS:
            key = ".".join((panel, *frame, g))
            checks[key], rows, values = process(jobs, i, g, meta["weights"][g])
            for j, (rec, series) in enumerate(rows):
                c = panel[j]
                tag = f"{panel}.{c}.{frame[-1]}.{g}"
                frames[key + "." + c] = rec
                points[tag].append(series)
                groups[tag].append(rec)
                doses[tag].append({k: v[:, j] for k, v in values.items()})
    count = tally(frames)
    check(len(frames) == 128 and count == 226560 <= p.FAMILY, "tails")
    passed = {
        k: paired.combine([r["comparisons"] for r in v]) for k, v in groups.items()
    }
    repeated = {}
    for k in passed:
        panel, tag = k.split(".", 1)
        if panel.endswith("1"):
            repeated[tag] = replicated(
                [passed[panel[:2] + n + "." + tag] for n in "12"]
            )
    return {
        **meta,
        "count": count,
        "checks": checks,
        "frames": frames,
        "passed": passed,
        "repeated": repeated,
        "robust": {k: decision(rec) for k, rec in repeated.items()},
        "coverage": {k: coverage(v) for k, v in doses.items()},
        "behavior": {k: summarize(v) for k, v in groups.items()},
        "intervals": {k: paired.intervals(v, seed=p.SEED) for k, v in points.items()},
    }


if __name__ == "__main__":
    print(json.dumps(main(), separators=(",", ":"), allow_nan=False))
