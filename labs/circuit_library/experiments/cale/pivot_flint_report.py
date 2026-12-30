"""Predeclared path, stability and joint-interference tests on disjoint stems."""

import json

from experiments.cale import pivot_flint as p
from experiments.cale import pivot_flint_data as d
from experiments.cale.causal_stats import check
from experiments.cale.pivot_lyra_report import Family

PATHS = {"live": "core", "held": "core.7"}


def route(last, first, j):
    gate = Family()
    a, b = last["arms"], first["arms"]
    eligible = all(f["baseline"]["eligible"] for f in (last, first))
    verdict = {}
    for arm in ("15", "core", "core.7"):
        k = arm.split(".")[0]
        suffix = arm[len(k) :]
        t = a[arm]["T"][:, j]
        passed = [
            gate.test(arm + ".zero", t),
            gate.test(arm + ".correct", a[p.NATIVE]["C"][:, j], a[arm]["C"][:, j]),
            gate.test(arm + ".first", t, b[arm]["T"][:, j]),
            *[
                gate.test(arm + "." + s, t, a[k + "." + s + suffix]["T"][:, j])
                for s in ("plus", "minus")
            ],
        ]
        matched = all(f["turns"][k]["group"]["matched"] for f in (last, first))
        clean = b[p.NATIVE]["C"][:, j]
        verdict[arm] = bool(
            eligible
            and matched
            and all(passed)
            and (clean & b[arm]["C"][:, j]).sum() >= 0.95 * clean.sum()
        )
    rest = a["rest"]["T"][:, j]
    tests = [
        gate.test("restore.drop", a["15"]["T"][:, j], rest),
        gate.test("restore.wins", a["rest"]["C"][:, j], a["15"]["C"][:, j]),
        *[
            gate.test("restore." + s, a["back." + s]["T"][:, j], rest)
            for s in ("plus", "minus")
        ],
    ]
    verdict["restore"] = (
        verdict["15"]
        and all(tests)
        and all(f["turns"]["back"]["group"]["matched"] for f in (first, last))
    )
    verdict["live"] = verdict["restore"] and verdict["core"]
    verdict["held"] = verdict["live"] and verdict["core.7"]
    return {"eligible": eligible, "passed": verdict, "tests": gate.tests}


def column(data, j):
    return {k: {name: y[:, j] for name, y in v.items()} for k, v in data.items()}


def effects(base, arm, path):
    b, y = base[path], arm[path]
    return {
        "response": base["clean"]["gap"] - arm["clean"]["gap"] - b["gap"] + y["gap"],
        "restore": y["C"].astype(int) - b["C"],
        "suppress": b["T"].astype(int) - y["T"],
    }


def assess(last, first, route, mode, j, scope, valid):
    orig = column(last["native"], j)
    test = Family()
    edits = [column(last["edits"][scope][mode + s], j) for s in p.SUFFIXES]
    edited = edits[0]
    before = orig["clean"]["C"]
    intact = before & edited["clean"]["C"]
    ctrl = first["native"]["clean"]["C"][:, j]
    kept = ctrl & first["edits"][scope][mode]["clean"]["C"][:, j]
    drift = abs(orig["clean"]["gap"] - edited["clean"]["gap"])
    stable = int((drift <= 1).sum())
    retention = intact.sum() >= 0.95 * before.sum() and kept.sum() >= 0.95 * ctrl.sum()
    paths = {}
    for path in PATHS:
        metrics = [effects(orig, e, path) for e in edits]
        comparisons = []
        for name, v in metrics[0].items():
            comparisons.append(
                test.test(path + "." + name + ".base", v, int(name == "response"))
            )
            for suffix, c in zip(("plus", "minus"), metrics[1:], strict=True):
                comparisons.append(
                    test.test(path + "." + name + "." + suffix, v, c[name])
                )
        sw = orig[path]["T"]
        restored = sw & edited[path]["C"]
        ok = bool(valid and route["passed"][path] and all(comparisons) and retention)
        paths[path] = {
            "original": int(sw.sum()),
            "restored": int(restored.sum()),
            "both": int((intact & restored).sum()),
            "T": [int(e[path]["T"].sum()) for e in edits],
            "C": [int(e[path]["C"].sum()) for e in edits],
            "response": [float(x["response"].mean()) for x in metrics],
            "pass": ok,
            "strong": bool(
                ok and stable >= 0.9 * 96 and restored.sum() >= 0.95 * sw.sum()
            ),
        }
    return {
        "paths": paths,
        "tests": test.tests,
        "kept": int(intact.sum()),
        "first_kept": int(kept.sum()),
        "drift": float(drift.mean()),
        "stable": stable,
    }


def interference(last, first, j, mode):
    test = Family()
    changes = {}
    for cue, f in (("last", last), ("first", first)):
        base, own, joint, foreign = [
            column(x, j)
            for x in (
                f["native"],
                *(f["edits"][k][mode] for k in ("own", "joint", "foreign")),
            )
        ]
        for key in p.STATES:
            changes[cue + "." + key] = [
                int((a[key]["mask"] != b[key]["mask"]).sum())
                for a, b in ((joint, own), (foreign, base))
            ]
            if cue == "last":
                a, b = [x[key]["C"] for x in (joint, own)]
                test.both(key + ".correct", a, b)
                if key != "clean":
                    t = base[key]["T"] & base["clean"]["C"]
                    test.both(
                        key + ".both",
                        a & t & joint["clean"]["C"],
                        b & t & own["clean"]["C"],
                    )
    if not mode.startswith("mean."):
        prior = last["edits"]["own"]["mean." + mode[-1]]

        def drift(x):
            return abs(last["native"]["clean"]["gap"][:, j] - x["clean"]["gap"][:, j])

        test.both("drift", drift(prior), drift(last["edits"]["own"][mode]))
    return {
        "tests": test.tests,
        "changes": changes,
        "exact": not any(sum(v) for v in changes.values()),
    }


def summaries(f):
    return {
        "eligibility": f["baseline"],
        "geometry": f["turns"],
        "scores": {
            k: [
                {
                    "C": int(x["C"][:, j].sum()),
                    "T": int(x["T"][:, j].sum()),
                    "gap": float(x["gap"][:, j].mean()),
                    "lead": float(x["lead"][:, j].mean()),
                }
                for j in (0, 1)
            ]
            for k, x in f["arms"].items()
        },
    }


def main(root=p.ROOT):
    jobs, meta = d.load(root)
    cells = {}
    frames = {}
    count = 0
    for i in range(1, 24, 2):
        last, first = d.align(jobs, i), d.align(jobs, i - 1)
        panel = p.PANELS[i // 8]
        tag = ".".join((panel, *p.FRAMES[i % 8][:2]))
        frames[tag] = {"last": summaries(last), "first": summaries(first)}
        for j, letter in enumerate(panel):
            path = route(last, first, j)
            count += len(path["tests"])
            row = {"route": path, "edits": {}}
            for mode in p.MODES:
                interference_record = interference(last, first, j, mode)
                count += len(interference_record["tests"])
                entry = {"interference": interference_record}
                for scope in p.SCOPES:
                    rec = assess(
                        last, first, path, mode, j, scope, meta["doses"][mode]["valid"]
                    )
                    count += len(rec["tests"])
                    entry[scope] = rec
                row["edits"][mode] = entry
            cells[tag + "." + letter] = row
    check(
        len(cells) == 24 and count == 24 * (19 + 6 * (2 * 18 + 10) + 8) <= p.FAMILY,
        "sign inventory",
    )
    return {**meta, "frames": frames, "cells": cells, "count": count}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
