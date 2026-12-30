"""Predeclared confirmation contrasts for the shared expert of block 39."""

import numpy as np

from experiments.cale import pivot_juniper as p
from experiments.cale import pivot_larch_effects as prev
from experiments.cale.causal_stats import check

sign = prev.sign
DIRECTIONS = {"positive": 1, "negative": -1}


def effects(values):
    check(values.shape == (96, len(p.CELLS), 4), "paired decoder grid")
    diff = values[:, :, :1] - values[:, :, 1:]
    y = dict(zip(p.CELLS, diff.transpose(1, 0, 2), strict=True))
    native = y["native"]
    out = {k: y[k] - native for k in ("product", "gate", "both")}
    out["gate_last"] = y["both"] - y["product"]
    downstream = {}
    for key in p.PICKS:
        opened, omit, act, up, plus, minus = (y[key + "." + q] for q in p.STEPS)
        vals = {
            "open": opened - native,
            "remove": y["product"] - omit,
            "act": act - native,
            "up": up - native,
            "interaction": opened - act - up + native,
            "act_minus_up": act - up,
        }
        out.update({key + "." + k: v for k, v in vals.items()})
        downstream[key + ".open"] = (plus - native, minus - native)
    return out, downstream


def evaluate(arms, k, valid):
    changed, rotated = effects(arms[k]["scores"])
    upstream = [effects(arms[k + "." + q]["scores"])[0] for q in ("plus", "minus")]
    geom = arms[k]["geometry"]
    tests, verdict, estimates, trials = {}, {}, {}, {}
    for name, rows in changed.items():
        values = rows[:, 0]
        trials[name] = values
        controls = {
            "row.plus": rows[:, 1],
            "row.minus": rows[:, 2],
            "up.plus": upstream[0][name][:, 0],
            "up.minus": upstream[1][name][:, 0],
        }
        if name in rotated:
            controls.update(
                {
                    "down." + q: x[:, 0]
                    for q, x in zip(("plus", "minus"), rotated[name], strict=True)
                }
            )
        estimates[name] = {
            "mean": float(values.mean()),
            "null_mae": {key: float(abs(v).mean()) for key, v in controls.items()},
        }
        verdict[name] = {}
        for direction, coef in DIRECTIONS.items():
            results = {
                key: sign(coef * values - abs(v))
                for key, v in {"zero": 0, **controls}.items()
            }
            tests.update(
                {f"{name}.{direction}.{side}": rec for side, rec in results.items()}
            )
            verdict[name][direction] = valid and all(
                row["pass"]
                for side, row in results.items()
                if not side.startswith("down.")
            )
            if name in rotated:
                matched = geom[name.split(".")[0]]["group"]["matched"]
                verdict[name]["specific." + direction] = (
                    valid and matched and all(row["pass"] for row in results.values())
                )
    check(len(tests) == 616 and p.FAMILY == prev.p.FAMILY, "planned family")
    return {
        "valid": valid,
        "tests": tests,
        "verdict": verdict,
        "geometry": geom,
        "estimates": estimates,
    }, trials


def decisions(rows):
    check(len(rows) == 4, "four wording checks")
    return {
        k: {
            direction: all(item["verdict"][k][direction] for item in rows)
            for direction in v
        }
        for k, v in rows[0]["verdict"].items()
    }


def joint(decisions):
    result = {}
    for key in p.PICKS:
        matched = {}
        for cue, direction in (("first", "positive"), ("last", "negative")):
            verdict = decisions[cue]
            matched[cue] = (
                verdict[key + ".open"]["specific." + direction]
                and verdict[key + ".remove"][direction]
            )
        result[key] = {**matched, "both": all(matched.values())}
    return result


def intervals(rows):
    check(len(rows) == 4, "same stems across wordings")
    keys = list(rows[0])
    means = np.stack([[r[key] for key in keys] for r in rows]).mean(0)
    check(means.shape == (len(keys), 96), "stem clustering")
    rng = np.random.default_rng(4652026)
    counts = rng.multinomial(96, np.full(96, 1 / 96), size=10000)
    lo, hi = np.quantile((counts @ means.T) / 96, [0.025, 0.975], axis=0)
    return {
        key: [float(y.mean()), float(l), float(h)]
        for key, y, l, h in zip(keys, means, lo, hi, strict=True)
    }
