"""Evaluate balanced causal effects separately from actual changes of answer."""

import numpy as np

from experiments.cale import axis_results as a
from experiments.cale import causal_axispart as p
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

FROZEN = "0ff51348ef689fadfd68f4ed052a91bcd401942c482d720cfc6616b1844eee5f"
N = 10
grid = a.grid


def diagnostics(blocks):
    check(len(blocks) == 192, "records")
    result = {}
    for h in p.HEADS:

        def read(*path, h=h):
            vals = []
            for b in blocks:
                v = b["axis"][h]
                for k in path:
                    v = v[k]
                vals.append(v)
            x = np.asarray(vals)
            check(x.shape == (192, 4) and np.isfinite(x).all(), "diagnostic layout")
            return x

        full, par, res = [read(k) for k in ("total", "parallel", "residual")]
        coef = read("projection")
        for i, b in enumerate(blocks):
            z = b["projection"]
            check(
                np.allclose(np.subtract(z[h], z["base"]), coef[i], rtol=0, atol=1e-10),
                "different projection",
            )
        check(
            (full > 0).all()
            and (par >= 0).all()
            and (res >= 0).all()
            and np.allclose(full**2, par**2 + res**2, rtol=1e-10, atol=0),
            "energy",
        )
        e = abs(read("error")).max()
        o = abs(read("orthogonal")).max()
        check(e < 1e-12 and o < 1e-10, "not decomposed")
        rec = {
            "reconstruction": float(e),
            "orthogonality": float(o),
            "fraction": a.describe((par / full) ** 2),
            "sites": {},
        }
        for op in p.OPS:
            for part, ideal in zip(p.PARTS, (par, res), strict=True):
                k = f"{op}_{part}"
                applied, err, observed = [
                    read(k, j) for j in ("applied", "rounding", "projected")
                ]
                check(
                    (applied >= 0).all()
                    and (err >= 0).all()
                    and (abs(applied - ideal) <= err + 1e-9).all(),
                    "quantization",
                )
                stats = {
                    "applied": a.describe(applied),
                    "zero": int((applied == 0).sum()),
                    "projection_error": a.describe(
                        abs(observed - (coef if part == "parallel" else 0))
                    ),
                    "relative_error": a.describe(err / np.maximum(ideal, 1e-30)),
                }
                if h == "erase":
                    for v in p.ROT:
                        err, cos, fixed = [
                            read(k, v, key) for key in ("error", "cos", "fixed")
                        ]
                        check(
                            (abs(err) <= 1e-9).all()
                            and (abs(cos) <= 1 + 1e-9).all()
                            and (fixed >= 0).all()
                            and (fixed <= 1 + 1e-9).all(),
                            "rotation",
                        )
                        stats[v] = {
                            "max_error": float(abs(err).max()),
                            "cos": a.describe(cos),
                            "fixed": a.describe(fixed),
                        }
                rec["sites"][k] = stats
        result[h] = rec
    return result


def loss(c, op, part):
    out = []
    for h in a.STUDY:
        new = c[f"{op}_{part}_{h}"]
        ref = c[h if h in p.HEADS else "erase"]
        out.append(c["base"] - new if op == "send" else new - ref)
    return np.stack(out)


def evaluate(gaps, winners, proj, e):
    projection = a.paired(proj, e)
    orig = grid.records.joint.interval(projection["base"][:, 0], N)
    delta = np.stack([projection["base"] - projection[h] for h in p.HEADS])
    signal = a.decide(delta[:, :, 0], N)
    specific = a.decide(a.specificity(delta), N)
    native = a.paired(gaps, e)
    choice = a.paired(winners, e)
    reference = grid.records.joint.interval(native["base"][:, 0], N)
    ref_choice = grid.records.joint.interval(choice["base"][:, 0], N)
    ready = orig["passes"] and signal["passes"]
    results = {}
    for part in p.PARTS:
        stages = {}
        for op in p.OPS:
            effects = loss(native, op, part)
            wins = loss(choice, op, part)
            others = loss(native, op, p.PARTS[1 - p.PARTS.index(part)])
            stages[op] = {
                "logit": a.decide(effects[:, :, 0], N),
                "specific": a.decide(a.specificity(effects), N),
                "winner": a.decide(wins[:, :, 0], N),
                "dominance": a.decide((effects - others)[:, :, 0], N),
            }
        ok = (
            ready
            and reference["passes"]
            and all(t["logit"]["passes"] for t in stages.values())
        )
        passed = {"logit": ok}
        for k in ("specific", "winner", "dominance"):
            passed[k] = (
                ok
                and (k != "winner" or ref_choice["passes"])
                and all(t[k]["passes"] for t in stages.values())
            )
        results[part] = {"operations": stages, "passed": passed}
    return {
        "reference": reference,
        "winner_reference": ref_choice,
        "signal": {
            "base": orig,
            "loss": signal,
            "specific": specific,
            "passed": ready,
            "selective": ready and specific["passes"],
        },
        "parts": results,
    }


def report(out, module=p, frozen=FROZEN):
    for name, digest in p.PARENTS.items():
        rec = preflight.read(out.parent / name / "report.json")
        check(
            lab_plan.digest(rec) == digest
            and rec["passed"]["projection"]["specific"] == 2,
            "parent changed",
        )
    rows, scores, proj, blocks = a.raw(out, module, frozen)
    logs = diagnostics(blocks)
    gaps, wins = grid.counts(rows, scores)
    signed = a.winner_values(wins)
    cells = {
        k: evaluate(gaps, signed, proj, e) for e, k in enumerate(grid.route.ENDINGS)
    }
    passed = {
        k: {
            key: sum(v["parts"][k]["passed"][key] for v in cells.values())
            for key in ("logit", "specific", "winner", "dominance")
        }
        for k in p.PARTS
    }
    return {
        "rules": frozen,
        "scores": lab_plan.digest(scores),
        "diagnostics": logs,
        "positions": grid.position_counts(wins),
        "shifts": a.shifts(wins),
        "gaps": {k: x.mean(0).tolist() for k, x in gaps.items()},
        "projection": {k: x.mean(0).tolist() for k, x in proj.items()},
        "passed": passed,
        "cells": cells,
    }


if __name__ == "__main__":
    grid.p.basis.prior.cli.main(p.NAME, report)
