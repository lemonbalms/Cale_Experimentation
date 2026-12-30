"""Compare frozen transport, live restoration and equal-size weight controls."""

import json
from collections import defaultdict
from itertools import permutations

import numpy as np

from experiments.cale import pivot_beech_effects as paired
from experiments.cale import pivot_kiwi as p
from experiments.cale import pivot_kiwi_data as data
from experiments.cale.causal_stats import check
from experiments.cale.pivot_elm_report import tally
from experiments.cale.pivot_palm_report import summarize


def delta(v, rotations, ctx):
    x, controls, ok = {}, {}, {}

    def response(arm, t, suffix=""):
        key = arm + suffix if arm != "original" else arm
        if t == "update":
            return v[key + "_live"] - v[key + "_frozen"]
        return v[key + "_" + t] - v[key + "_source"]

    for arm in p.BASES:
        for t in p.STAGES:
            k = arm + "_" + t
            x[k] = response(arm, t)
            if t == "update":
                a, b = arm + "_live", arm + "_frozen"
                controls[k] = {s: controls[a][s] - controls[b][s] for s in p.NULLS}
                ok[k] = ok[a] and ok[b]
            else:
                controls[k] = {s: rotations[k][s] - v[arm + "_source"] for s in p.NULLS}
                ok[k] = ctx["controls"][k]["matched"] and (
                    arm == "original" or ctx["weights"][arm]["valid"]
                )
    for a, b in p.CHANGES:
        for t in p.STAGES:
            k = f"{a}_vs_{b}_{t}"
            x[k] = response(a, t) - response(b, t)
            controls[k] = {
                s: response(a, t, "_" + s) - response(b, t, "_" + s) for s in p.NULLS
            }
            ok[k] = ok[a + "_" + t] and ok[b + "_" + t]
    check(set(x) == set(p.TESTS), "comparisons")
    return x, controls, ok


def allocation(z):
    parts = np.zeros((len(z), 3))
    for order in permutations(range(3)):
        mask = 0
        for j in order:
            added = mask | (1 << j)
            parts[:, j] += (z[:, added] - z[:, mask]) / 6
            mask = added
    check(
        np.allclose(z[:, 0] + parts.sum(1), z[:, 7], atol=1e-10, rtol=1e-11),
        "allocation",
    )
    return parts


def fit(observed, forecast):
    power = np.linalg.norm(observed)
    err = forecast - observed
    match = float((np.sign(observed) == np.sign(forecast)).mean())
    rel = float(np.linalg.norm(err) / power) if power else None
    return {
        "mean": float(observed.mean()),
        "estimate": float(forecast.mean()),
        "mae": float(abs(err).mean()),
        "sign": match,
        "relative": rel,
        "pass": rel is not None and rel <= 0.20 and match >= 0.85,
    }


def calibration(rows):
    result = {}
    for k in p.BASES:
        z = np.concatenate([q[k] for q in rows])
        check(z.shape == (384, 11), "384 predictions")
        result[k] = {
            "frozen": fit(z[:, 9], z[:, 7]),
            "live": fit(z[:, 10], z[:, 7]),
            "scalar": float(z[:, 0].mean()),
            "factors": dict(
                zip(
                    ("norm", "gain_rms", "gate"),
                    allocation(z).mean(0).tolist(),
                    strict=True,
                )
            ),
            "closure": float(abs(z[:, 7] - z[:, 8]).max()),
            "single": {
                name: fit(z[:, 9], z[:, mask])
                for name, mask in (("norm", 1), ("gain_rms", 2), ("gate", 4))
            },
        }
    return result


def measure(v, rotations, ctx, predictions, mindex):
    effects, controls, valid = delta(v, rotations, ctx)
    rows = {
        k: np.column_stack(
            (z, effects[k + "_frozen"][:, mindex], effects[k + "_live"][:, mindex])
        )
        for k, z in predictions.items()
    }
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
        for k, z in effects.items()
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
    return {"comparisons": tests, "behavior": behavior}, series, rows


def process(jobs, i, g):
    truth, ctx = data.context(jobs, i, g)

    def read(*path):
        return data.read(jobs, i, "routes", g, *path)

    v = {k: read("scores", k) for k in sorted(data.NAMES)}
    turns = {k: {s: read("controls", k, s) for s in p.NULLS} for k in p.DIRECT}
    forecasts = {k: read("predictions", k) for k in p.BASES}
    results = []
    for j in range(2):

        def metrics(rows, j=j):
            return {k: data.metrics(z[:, j], truth[:, j]) for k, z in rows.items()}

        results.append(
            measure(
                metrics(v),
                {k: metrics(rec) for k, rec in turns.items()},
                ctx,
                {k: z[:, j] for k, z in forecasts.items()},
                p.METRICS.index(p.CHANNELS[g][2]),
            )
        )
    return ctx, results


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
    groups, points, forecasts = (defaultdict(list) for _ in range(3))
    checks, frames = {}, {}
    for i in range(32):
        panel = p.PANELS[i // 8]
        frame = p.FRAMES[i % 8]
        for g in p.CHANNELS:
            key = ".".join((panel, *frame, g))
            checks[key], rows = process(jobs, i, g)
            for j, (rec, series, z) in enumerate(rows):
                c = panel[j]
                tag = f"{panel}.{c}.{frame[-1]}.{g}"
                frames[key + "." + c] = rec
                points[tag].append(series)
                groups[tag].append(rec)
                forecasts[tag].append(z)
    count = tally(frames)
    check(len(frames) == 128 and count == 184320 <= p.FAMILY, "tails")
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
        "predictions": {k: calibration(v) for k, v in forecasts.items()},
        "behavior": {k: summarize(v) for k, v in groups.items()},
        "intervals": {k: paired.intervals(v, seed=p.SEED) for k, v in points.items()},
    }


if __name__ == "__main__":
    print(json.dumps(main(), separators=(",", ":"), allow_nan=False))
