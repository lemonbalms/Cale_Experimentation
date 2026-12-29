"""Estimate writing, compensation, amplification and joint effects separately."""

from itertools import permutations
from math import hypot

import numpy as np

from experiments.cale import axis_results as a
from experiments.cale import causal_headjoint as p
from experiments.cale import causal_origincheck_report as confirm
from experiments.cale import causal_originscan_report as scan
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

FROZEN = "83ae623dd290faa35a0716b6835c6d17bbc1b03ba9ab94b369570b9b7ca74bd5"
N = 36
grid = a.grid


def select(values, norms):
    by_head = values["head"]
    pool = {h: n for (i, h), n in norms.items() if i == 18}
    picked = sorted(pool, key=lambda h: (-scan.minimum(by_head[18, h]), h))[:4]
    check(
        set(picked) == set(p.HEADS["target"]) and picked[0] == 24,
        "inconsistent shortlist",
    )
    return pool


def match(norms):
    remaining = sorted(set(norms) - set(p.HEADS["target"]) - {12, 16})
    reference = p.HEADS["target"][1:]

    def size(u):
        return hypot(*(norms[h] for h in u))

    def rank(group):
        return (
            max(
                abs(norms[x] / norms[y] - 1)
                for x, y in zip(group, reference, strict=True)
            ),
            abs(size(group) / size(reference) - 1),
            group,
        )

    selected = [p.HEADS["target"]]
    for h in (12, 16):
        best = min(
            rank(g)
            for g in permutations(remaining, 3)
            if abs(size(g) / size(reference) - 1) < 0.01
        )[2]
        selected.append([h, *best])
        remaining = sorted(set(remaining) - set(best))
    check(selected == list(p.HEADS.values()), "different head controls")
    return {k: size(p.ids(k)) for k in p.NAMES}


def provenance(out):
    records = []
    for name, digest in p.PARENTS.items():
        r = preflight.read(out.parent / name / "report.json")
        check(lab_plan.digest(r) == digest, "parent result changed")
        records.append(r)
    check(
        not any(
            all(r["passed"][k]["logit"] == 2 for r in records)
            for k in ("parallel", "residual")
        ),
        "replicated L19 component",
    )
    norms = None
    for m in (scan, confirm):
        v, n, _ = scan.load(out.parent / m.p.NAME, m.p, m.FROZEN)
        group = match(select(v, n))
        check(norms is None or norms == group, "weights changed")
        norms = group
    for shard in p.weight.order.SHARDS:
        d = preflight.read(out / f"part-{shard}.json")
        check(
            set(d["groups"]) == set(norms)
            and all(abs(d["groups"][k] / v - 1) < 1e-6 for k, v in norms.items()),
            "wrong projection sizes",
        )
    return norms


def diagnostics(blocks, rows):
    check(len(blocks) == 192, "batch size")
    incoming = {k: {} for k in p.EARLY}
    for d in blocks:
        check(
            set(d["incoming"]) == set(incoming)
            and d["incoming"]["restore"]
            == d["incoming"]["base"]
            == d["incoming"]["noop"],
            "pre-MoE projection",
        )
        for k, v in d["incoming"].items():
            check(np.isfinite(v).all(), "incoming")
            incoming[k].update(zip(d["ids"], v, strict=True))
    logs = {}
    for g in p.BLOCKS:
        q = [d["rotations"][g] for d in blocks]
        size = np.array([v["norm"] for v in q])
        check(size.shape == (192, 4) and (size > 0).all(), "empty clamp")
        rec = {"size": a.describe(size)}
        for name in ("rot1", "rot2"):
            rec[name] = {}
            for m in ("error", "cos", "fixed"):
                x = np.array([d[name][m] for d in q])
                check(x.shape == (192, 4) and (abs(x) <= 1 + 1e-9).all(), "rotation")
                if m == "error":
                    check((abs(x) <= 1e-9).all(), "norm")
                rec[name][m] = a.describe(x)
        logs[g] = rec
    return logs, a.by_id(incoming, rows)


def losses(data, e):
    v = a.paired(data, e)
    result = {}
    for g in p.BLOCKS:
        natural = np.stack([v["base"] - v[g + "_" + s] for s in p.SETS])
        fixed = np.stack([v["base"] - v["fixed_" + g + "_" + s] for s in p.SETS])
        rot = np.stack([v[g + "_target"] - v[k + "_" + g] for k in ("rot1", "rot2")])
        result[g] = {
            "loss": natural,
            "fixed": fixed,
            "compensation": np.concatenate([fixed - natural, rot]),
        }
    return v, result


def evaluate(data, e):
    v, groups = losses(data, e)
    base = grid.records.joint.interval(v["base"][:, 0], N)
    out = {}

    def compare(x):
        return a.decide(x[:, :, 0], N)

    for g, d in groups.items():
        tests = {k: compare(x) for k, x in d.items()}
        tests["amplification"] = compare(-d["compensation"])
        ok = {k: base["passes"] and t["passes"] for k, t in tests.items()}
        ok["compensation"] &= ok["fixed"]
        ok["amplification"] &= ok["loss"]
        out[g] = {"tests": tests, "passed": ok}
    total = groups["four"]["loss"]
    diff = total - groups["one"]["loss"] - groups["three"]["loss"]
    comparison = {g: compare(total - groups[g]["loss"]) for g in ("one", "three")}
    larger = compare(diff)
    smaller = compare(-diff)
    joint = out["four"]["passed"]["loss"]
    return {
        "base": base,
        "groups": out,
        "excess": comparison,
        "positive": larger,
        "negative": smaller,
        "passed": {
            "greater": joint and all(t["passes"] for t in comparison.values()),
            "positive": joint and larger["passes"],
            "negative": base["passes"] and smaller["passes"],
        },
    }


def report(out, module=p, frozen=FROZEN):
    norms = provenance(out)
    rows, z, proj, blocks = a.raw(
        out,
        module,
        frozen,
        arms=p.ARMS,
        replays=[(g + "_target", "replay_" + g) for g in p.BLOCKS],
    )
    logs, pre = diagnostics(blocks, rows)
    gaps, wins = grid.counts(rows, z)
    measures = {"signal": proj, "score": gaps, "winner": a.winner_values(wins)}
    cells = {
        k: {end: evaluate(v, e) for e, end in enumerate(grid.route.ENDINGS)}
        for k, v in measures.items()
    }
    passed = {}
    for m, by in cells.items():
        passed[m] = {
            g: {
                k: sum(r["groups"][g]["passed"][k] for r in by.values())
                for k in ("loss", "compensation", "amplification")
            }
            for g in p.BLOCKS
        }
        passed[m]["joint"] = {
            k: sum(r["passed"][k] for r in by.values())
            for k in ("greater", "positive", "negative")
        }
    readouts = {
        k: {key: x.mean(0).tolist() for key, x in v.items()}
        for k, v in (measures | {"pre": pre}).items()
    }
    return {
        "rules": frozen,
        "scores": lab_plan.digest(z),
        "sizes": norms,
        "rotations": logs,
        "positions": grid.position_counts(wins),
        "averages": readouts,
        "cells": cells,
        "passed": passed,
    }


if __name__ == "__main__":
    grid.p.basis.prior.cli.main(p.NAME, report)
