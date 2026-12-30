"""Reconstruct background effects on pair contrasts, with final projection precision audit."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np

from experiments.cale import pivot_arrow_report as r
from experiments.cale import pivot_kernel_report as kernel
from experiments.cale import pivot_weave as p
from experiments.cale.causal_stats import check


def validate(row, i):
    check(
        set(row) == {"scores", "precise", "turns", "prefix_checks"}
        and row["prefix_checks"] == 4
        and set(row["turns"]) == set(p.CONTROLS)
        and set(row["scores"]) == set(row["precise"]) == set(p.ARMS),
        "412 coverage",
    )
    for k, sc in row["scores"].items():
        r.base.r.screen.validate(sc)
        r.base.r.numbers(row["precise"][k], (64,))
    for x in row["turns"].values():
        r.validate_gram(x, (64,))


def diagnose(field):
    return {
        "controls": {k: r.turns(field("turns", k)) for k in p.CONTROLS},
        "precise": {k: field("precise", k) * [1, -1] for k in p.ARMS},
    }


def residual(scores, kind):
    out = {}
    for key in p.MIX:
        x, y, z, w = (scores[p.label(key, k)][kind] for k in p.CORNERS)
        out[key] = ((z + w) - (x + y)) @ np.array([0.5, -0.5])
    return out


def allocate(raw):
    total = raw["0"]

    def observed(i):
        return raw[str(i)] if i < 8 else -raw[str(i ^ 15)]

    d = [(total - observed(i)) / 2 for i in range(16)]
    parts = kernel.contributions(d)
    terms = {"total": total}
    summary = {str(i): observed(i) for i in range(8)}
    for name, bit in zip(p.SOURCES, p.BITS, strict=True):
        single = d[bit]
        phi = parts[bit]
        summary[name] = phi
        terms[name + ".single"] = single
        terms[name + ".phi"] = phi
        terms[name + ".retain"] = single - 0.8 * total
        terms[name + ".upper"] = 0.2 * total - (total - single)
        terms[name + ".lower"] = 0.2 * total + (total - single)
        for other in p.BITS:
            if bit != other:
                terms[name + ".over." + str(other)] = phi - parts[other]
        if name in p.CONTROLS:
            for sense in ("plus", "minus"):
                rotated = (total - raw[name + "_" + sense]) / 2
                terms[name + "." + sense] = single - rotated
    check(len(terms) == 39 and len(summary) == 12, "decomposition tests")
    return terms, summary


def contrasts(raw, precise):
    out = {}
    a, left = allocate(raw)
    b, right = allocate(precise)
    for kind, data in (("raw", a), ("precise", b)):
        out.update({kind + "." + k: v for k, v in data.items()})
    for k in left:
        delta = left[k] - right[k]
        out[k + ".high"] = 0.05 - delta
        out[k + ".low"] = 0.05 + delta
    check(len(out) == 102, "precision terms")
    return out


def decide(tests, controls, eligible):
    def ok(*names):
        return r.passed(
            tests,
            [
                m + "." + typ + "." + k
                for m in ("last", "cue")
                for typ in ("raw", "precise")
                for k in names
            ],
        )

    base = eligible and ok("total")
    effects = {}
    for name, bit in zip(p.SOURCES, p.BITS, strict=True):

        def edge(*keys, tag=name):
            return ok(*(tag + "." + k for k in keys))

        positive = base and edge("single", "phi")
        controlled = (
            positive and name in p.CONTROLS and controls[name] and edge("plus", "minus")
        )
        valid = controlled if name in p.CONTROLS else positive
        effects[name] = {
            "positive": positive,
            "controlled": controlled,
            "retention": valid and edge("retain", "upper", "lower"),
            "largest": valid
            and all(controls.values())
            and edge(*("over." + str(other) for other in p.BITS if other != bit)),
        }
    eq = {
        key: eligible
        and r.passed(
            tests,
            [
                m + "." + key + "." + tail
                for m in ("last", "cue")
                for tail in ("high", "low")
            ],
        )
        for key in (*map(str, range(8)), *p.SOURCES)
    }
    return {"total": base, "sources": effects, "precision": eq}


def analyze(rows, i):
    start = i // 4 * 4
    frames = [a for a, _ in rows[start : start + 4]]
    eligible = all(v["baseline"]["eligible"] for v in frames)
    controls = {
        k: all(v["controls"][k]["group"]["matched"] for v in frames) for k in p.CONTROLS
    }
    pair = [y for x, y in rows[i : i + 2]]
    data = {}
    means = {}
    for name, kind in (("raw", "diff"), ("precise", "precise")):
        first, last = (residual(frame, kind) for frame in pair)
        data[name] = {
            "first": first,
            "last": last,
            "cue": {k: last[k] - first[k] for k in last},
        }
        means[name] = {
            m: {k: float(v.mean()) for k, v in vals.items()}
            for m, vals in data[name].items()
        }
    terms = {}
    for m in ("last", "cue"):
        terms.update(
            {
                m + "." + k: v
                for k, v in contrasts(data["raw"][m], data["precise"][m]).items()
            }
        )
    tests = r.assess(terms, p.FAMILY)
    plan = SimpleNamespace(ARMS=(r.NATIVE, *p.STRICT), FAMILY=p.FAMILY)
    return {
        "eligible": eligible,
        "controls": controls,
        "means": means,
        "tests": tests,
        "verdict": decide(tests, controls, eligible),
        "strict": {
            label: r.stop_tests(pair, j, plan)
            for j, label in enumerate(p.PANELS[i // 8])
        },
    }


def main(root=p.ROOT):
    jobs, hashes, fold = r.base.load(
        root, p, "weave", 412, "lattice", validate, source_id=406
    )
    axis = "pivot-ruler.json"
    hashes[axis] = hashlib.sha256((root / axis).read_bytes()).hexdigest()
    check(hashes[axis] == p.AXES, "provenance")
    rows = [r.collect(jobs, i, p, diagnose) for i in range(24)]
    frames = {}
    cells = {}
    for i, (frame, scores) in enumerate(rows):
        fields = frame.pop("precise")
        deviations = []
        for k, a in fields.items():
            scores[k]["precise"] = a
            deviations.append(np.abs(a - scores[k]["diff"]))
        frame["max_rounding"] = float(np.max(deviations))
        tag = ".".join((p.PANELS[i // 8], *p.FRAMES[i % 8]))
        frames[tag] = frame
    for i in range(0, 24, 2):
        tag = ".".join((p.PANELS[i // 8], *p.FRAMES[i % 8][:2]))
        cells[tag] = analyze(rows, i)
    count = sum(
        len(x["tests"]) + sum(map(len, x["strict"].values())) for x in cells.values()
    )
    check(count == 2832 <= p.FAMILY, "412 test count")
    return {
        "spec": p.spec(),
        "hashes": hashes,
        "fold": fold,
        "count": count,
        "frames": frames,
        "cells": cells,
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
