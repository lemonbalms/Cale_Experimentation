"""Recompute axis effects directly by input identifiers, including ties and repairs."""

import json
from pathlib import Path
from statistics import mean

from experiments.cale import causal_axispart_report as report
from experiments.cale import lab_plan, preflight
from experiments.cale import writer_audit as writer
from experiments.cale.causal_stats import check

old = writer.old
CURRENT = ("axispart", "axischeck")


def history():
    seen = writer.history()
    for k in writer.CURRENT:
        group = {tuple(sorted(r["list"])) for r in old.experiment(k).rows()}
        check(len(group) == 48 and not seen & group, "past overlap")
        seen.update(group)
    check(len(seen) == 3600, "past coverage")
    return seen


def previous(rows, scores):
    gaps = writer.dose.reconstruct(rows, scores)
    decisions = {}
    for r in rows:
        tag = (
            r["block"],
            r["style"] // 2,
            ("L" if r["left"] else "R") + str(r["k"]),
            r["suffix"],
        )
        z = {}
        for k, v in scores.items():
            i = old.winner(v[r["id"]])
            z[k] = (
                0
                if i < 0
                else {0: -1, 1: 0, 2: 0, 3: 1}[r["list"].index(r["options"][i])]
            )
        decisions[tag] = z
    return gaps, decisions


def verify_test(test, target, controls):
    for k, row in test["tests"].items():
        values = (
            target
            if k == "effect"
            else [x - abs(y) for x, y in zip(target, controls[k], strict=True)]
        )
        check(abs(mean(values) - row["ci"][1]) < 1e-10, "mean")
        panels = (mean(values[:24]), mean(values[24:]))
        check(
            all(abs(x - y) < 1e-10 for x, y in zip(panels, row["panels"], strict=True)),
            "panels",
        )
        check(row["passes"] == (min(*panels, row["ci"][0]) > 0), "panel gate")
    check(
        test["passes"] == all(x["passes"] for x in test["tests"].values()),
        "combined test",
    )


def movement(data, e, op, name, h, q):
    start, end = ("base", f"{op}_{name}_{h}")
    if op == "repair":
        start, end = end, h if h in report.p.HEADS else "erase"

    def single(b, s):
        row = data[b, e, q, s]
        return row[start] - row[end]

    return [single(b, 1) - single(b, 0) for b in range(48)]


def direct(data, e, op, name, tag):
    out = {}
    for h in report.a.STUDY:
        x = movement(data, e, op, name, h, "R1")
        if tag == "specific":
            other = [movement(data, e, op, name, h, q) for q in ("R4", "L1", "L4")]
            x = [z - mean(abs(t[i]) for t in other) for i, z in enumerate(x)]
        if tag == "dominance":
            alt = "parallel" if name == "residual" else "residual"
            v = movement(data, e, op, alt, h, "R1")
            x = [a - b for a, b in zip(x, v, strict=True)]
        out[h] = x
    return out


def accuracy(blocks, rows):
    # Assess quantization on the target receiver without discarding small coefficients.
    byid = {r["id"]: r for r in rows}
    partitions = {0: [], 1: []}
    for b in blocks:
        info = b["axis"]["erase"]
        r = byid[b["ids"][0]]
        check(
            not r["left"] and r["k"] == 1 and r["suffix"] == b["suffix"], "R1 alignment"
        )
        partitions[r["suffix"]].append(info)
    results = {}
    for s, group in partitions.items():
        check(len(group) == 96, "R1 coverage")
        metrics = {}
        coef = [x["projection"][0] for x in group]
        for op in report.p.OPS:
            tag = op + "_parallel"
            applied = [x[tag]["projected"][0] for x in group]
            norms = [x["parallel"][0] for x in group]
            errors = [x[tag]["rounding"][0] for x in group]
            check(min(norms) > 0, "empty target projection")
            absolute = sum(map(abs, coef))
            residual = [x[op + "_residual"]["projected"][0] for x in group]
            metrics[op] = {
                "intended": mean(coef),
                "applied": mean(applied),
                "relative_rounding": mean(
                    x / y for x, y in zip(errors, norms, strict=True)
                ),
                "retained_projection": sum(map(abs, applied)) / absolute,
                "absolute_projection_error": sum(
                    abs(x - y) for x, y in zip(applied, coef, strict=True)
                )
                / absolute,
                "residual_leakage": sum(map(abs, residual)) / absolute,
            }
        results[str(s)] = metrics
    return results


def audit(root):
    seen = history()
    trials = {}
    n = 0
    for i, k in enumerate(CURRENT, 108):
        m = old.experiment(k)
        path = root / m.NAME
        check(m.NAME == f"{k}-{i}", "run")
        rec = old.experiment(k + "_report").report(path)
        check(rec == preflight.read(path / "report.json"), "different outcome")
        rows, z, _, blocks = report.a.raw(path, m, rec["rules"])
        old.check_rows(rows, k)
        group = {tuple(sorted(r["list"])) for r in rows}
        check(len(group) == 48 and not group & seen, "reused")
        seen.update(group)
        writer.dose.grid.verify_positions(old.counts(rows, z, k), rec["positions"])
        gaps, decisions = previous(rows, z)
        for j, end in enumerate(writer.ENDINGS):
            for name, r in rec["cells"][end]["parts"].items():
                for op, t in r["operations"].items():
                    for tag, v in t.items():
                        data = decisions if tag == "winner" else gaps
                        res = direct(data, j, op, name, tag)
                        verify_test(v, res["erase"], res)
        n += len(rows) * len(z)
        trials[m.NAME] = {
            "lists": lab_plan.digest(sorted(group)),
            "report": lab_plan.digest(rec),
            "scores": rec["scores"],
            "rules": rec["rules"],
            "rows": len(rows),
            "arms": len(z),
            "passed": rec["passed"],
            "rounding_r1": accuracy(blocks, rows),
            "raw": [
                lab_plan.digest(preflight.read(path / f"part-{j}.json"))
                for j in range(3)
            ],
        }
    return {"disjoint_since_36": len(seen), "score_vectors": n, "trials": trials}


if __name__ == "__main__":
    print(json.dumps(audit(Path(__file__).parent), indent=2))
