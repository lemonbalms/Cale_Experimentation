"""Frozen replication, directional gap decomposition and complete write factorial."""

import json

import numpy as np

from experiments.cale import pivot_elm as p
from experiments.cale import pivot_elm_data as data
from experiments.cale import pivot_flint_report as old
from experiments.cale.causal_stats import check
from experiments.cale.pivot_lyra_report import Family


def delta(x):
    return x[:, 0].astype(float) - x[:, 1]


def shapley(loss):
    # Work in sixths until testing so an exact tie stays a tie.
    check(loss.shape == (8, 96, 2), "all backgrounds")
    values = {}
    for name, bit in p.BITS.items():
        summed = sum(
            (loss[mask | bit] - loss[mask]) * (2 if mask in (0, 7 - bit) else 1)
            for mask in range(8)
            if not mask & bit
        )
        values[name] = summed
    check(
        np.allclose(sum(values.values()), 6 * (loss[7] - loss[0]), rtol=0, atol=1e-10),
        "path efficiency",
    )
    return values


def diagnose(paths):
    y = np.stack([x["loss"] for x in paths])
    test = Family()
    writes = {}
    for name, total in shapley(y).items():
        bit = p.BITS[name]
        a, b = total.T
        for key, x in (("A", a), ("C", b), ("diff", a - b)):
            test.both(name + "." + key, x, 0)
        writes[name] = {
            "alone": (y[bit] - y[0]).mean(0).tolist(),
            "drop": (y[7] - y[7 - bit]).mean(0).tolist(),
            "average": (total.mean(0) / 6).tolist(),
        }
    return {"writes": writes, "tests": test.tests}


def counts(rec):
    return {
        k: rec[k].sum(0).tolist()
        for k in ("T", "flip", "kept", "tie", "listed", "outside", "blocked")
    }


def score(last, first, key, m, valid):
    x = last["arms"][key][m]
    u = first["arms"][key][m]
    rotations = [last["arms"][key + s][m] for s in p.SUFFIXES[1:]]
    test = Family()
    native = last["native"]["gap"]
    diff = delta(x["loss"])
    check(
        np.array_equal(-delta(x["gap"]), -delta(native) + diff), "paired decomposition"
    )
    for k, v in (
        ("post", -delta(x["gap"])),
        ("loss", diff),
        ("flip", delta(x["flip"])),
        ("T", delta(x["T"])),
    ):
        test.both(k, v, 0)
    controls = list(zip(("plus", "minus", "first"), [*rotations, u], strict=True))
    for k, v in controls:
        test.both("diff." + k, diff, delta(v["loss"]))
    specific = []
    for j, letter in enumerate("AC"):
        y = x["loss"][:, j]
        passed = [test.test(letter + ".zero", y)]
        for k, v in controls:
            passed.append(test.test(letter + "." + k, y, v["loss"][:, j]))
        retention = (
            u["retained"][:, j].sum() >= 0.95 * first["native"]["correct"][:, j].sum()
        )
        specific.append(bool(valid and all(passed) and retention))
    return {
        **counts(x),
        "gap": x["gap"].mean(0).tolist(),
        "loss": x["loss"].mean(0).tolist(),
        "first_kept": u["retained"].sum(0).tolist(),
        "controls": {k: v["loss"].mean(0).tolist() for k, v in controls},
        "rotation_T": [v["T"].sum(0).tolist() for v in rotations],
        "tests": test.tests,
        "specific": specific,
    }


def panel(last, first):
    eligible = all(r["eligibility"]["eligible"] for r in (last, first))
    tests = Family()
    tests.both("native", -delta(last["native"]["gap"]), 0)
    rows = {}
    for key in p.LEVELS:
        geom = {
            cue: x["geometry"][key] for cue, x in (("first", first), ("last", last))
        }
        valid = eligible and all(rec["valid"] for rec in geom.values())
        rows[key] = {
            "geometry": geom,
            "masks": [score(last, first, key, m, valid) for m in range(8)],
            **diagnose(last["arms"][key]),
        }
    return {
        "first": first["eligibility"],
        "last": last["eligibility"],
        "tests": tests.tests,
        "native": last["native"]["gap"].mean(0).tolist(),
        "full": counts(last["full"]),
        "levels": rows,
    }


def context(plain, primed):
    test = Family()
    effect = {}
    for key in p.LEVELS:
        for m in (0, 7):
            for name in ("loss", "T"):
                a, b = [delta(x["arms"][key][m][name]) for x in (primed, plain)]
                k = f"{key}.{m}.{name}"
                test.both(k, a, b)
                effect[k] = float((a - b).mean())
    return {"effect": effect, "tests": test.tests}


def replication(jobs, i, valid):
    last, first = [data.d.align(jobs, n, plan=p) for n in (i, i - 1)]
    cells = {}
    for j, k in enumerate("BD"):
        path = old.route(last, first, j)
        recovery = old.assess(last, first, path, p.MODE, j, "own", valid)
        overlap = last["native"]["live"]["T"][:, j] & last["native"]["held"]["T"][:, j]
        cells[k] = {"route": path, "edit": recovery, "overlap": int(overlap.sum())}
    return {"cells": cells, "first": old.summaries(first), "last": old.summaries(last)}


def tally(obj):
    if isinstance(obj, list):
        return sum(map(tally, obj))
    if not isinstance(obj, dict):
        return 0
    return sum(len(x) if k == "tests" else tally(x) for k, x in obj.items())


def main(root=p.ROOT):
    jobs, meta = data.load(root)
    frames = {}
    for i in range(1, 8, 2):
        row = {"BD": replication(jobs, i, meta["dose"]["valid"])}
        contexts = []
        for group in (1, 2):
            last, first = [data.align(jobs, n + group * 8) for n in (i, i - 1)]
            row[p.GROUPS[group]] = panel(last, first)
            contexts.append(last)
        row["context"] = context(*contexts)
        frames[".".join(p.FRAMES[i][:2])] = row
    n = tally(frames)
    check(
        n == 8 * 37 + 8 * (2 + 4 * (8 * 22 + 18)) + 4 * 4 * 2 * 4 <= p.FAMILY,
        "test family",
    )
    return {**meta, "frames": frames, "count": n}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
