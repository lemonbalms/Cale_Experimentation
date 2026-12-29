"""Separate causal effects on the representation, choice scores and mediation."""

import numpy as np

from experiments.cale import causal_crosscue_report as grid
from experiments.cale import causal_gate_report as gate
from experiments.cale import causal_writeredit as p
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

FROZEN = "d959d1b88ac62f4c26e038547296bb92e859e3490a3a79fda39cf3e14ef0c617"
N = 5


def raw(out, module, frozen):
    for key, digest in p.PARENTS.items():
        rec = preflight.read(out.parent / key / "report.json")
        check(lab_plan.digest(rec) == digest, "origin report")
        if key == "origincheck-105":
            check(rec["passed"]["head"], "ineligible head")
        else:
            check(rec["nominees"]["head"] == p.NOMINEE, "nominee")
    rules = module.contract()
    rows = module.rows()
    check(
        lab_plan.digest(rules) == frozen
        and preflight.read(out / "rules.json") == rules,
        "edit conditions",
    )
    scores = {k: {} for k in p.ARMS}
    proj = {k: {} for k in p.ARMS}
    for shard in p.weight.order.SHARDS:
        d = preflight.read(out / f"part-{shard}.json")
        group = [r for r in rows if r["block"] % 3 == int(shard)]
        check(
            d["rows"] == lab_plan.digest(group)
            and d["rules"] == frozen
            and set(d["scores"]) == set(scores),
            "rows",
        )
        check(
            d["shape"] == [2048, 4096]
            and d["columns"] in (128, 256)
            and len(d["norms"]) == 3
            and np.allclose(d["norms"], p.NOMINEE["norms"], rtol=1e-6, atol=0),
            "projection",
        )
        check(
            max(abs(x / d["norms"][0] - 1) for x in d["norms"]) < 0.01,
            "unmatched controls",
        )
        check(
            [k for trace in d["diagnostics"] for k in trace["ids"]]
            == [r["id"] for r in group],
            "alignment",
        )
        for k, v in d["scores"].items():
            gate.correct(group, v)
            scores[k].update(v)
        for b in d["diagnostics"]:
            check(
                b["basis"] == p.prior.DIGEST
                and b["tokens"] == module.RULES["tokens"]
                and len(b["ids"]) == 4
                and all(x[:2] == [25, 28] and x[2] == x[5] - 56 for x in b["offsets"]),
                "source",
            )
            for k, u in b["projection"].items():
                check(np.isfinite(u).all(), "invalid projection")
                proj[k].update(zip(b["ids"], u, strict=True))
    for d in (scores, proj):
        check(
            d["base"] == d["restore"] == d["noop"] and d["replay"] == d["erase"],
            "recovery",
        )
    for k in p.GROUPS:
        check(
            proj["via_" + k] == proj[k] and proj["cut_" + k] == proj["base"],
            "L19 transfer",
        )
    readout = {
        k: np.array([v[r["id"]] for r in rows]).reshape(48, 2, 2, 4)
        for k, v in proj.items()
    }
    return rows, scores, readout


def effects(values, e):
    contrasts = {k: x[:, e, 1] - x[:, e, 0] for k, x in values.items()}
    return contrasts, {k: contrasts["base"] - u for k, u in contrasts.items()}


def compare(x):
    return grid.cue.tests(
        {"effect": x[0], "net1": x[0] - abs(x[1]), "net2": x[0] - abs(x[2])}, N
    )


def evaluate(values, e):
    contrasts, changes = effects(values, e)
    ref = grid.records.joint.interval(contrasts["base"][:, 0], N)
    full = np.stack([changes[k] for k in p.GROUPS])
    results = compare(full[:, :, 0])
    selective = compare(full[:, :, 0] - abs(full[:, :, 1:]).mean(2))
    passed = ref["passes"] and results["passes"]
    return {
        "reference": ref,
        "loss": results,
        "specific": selective,
        "mean": {k: v.mean(0).tolist() for k, v in contrasts.items()},
        "passed": {"loss": passed, "specific": passed and selective["passes"]},
    }


def pathway(gaps, e):
    _, changes = effects(gaps, e)
    return {
        "via": compare([changes["via_" + k][:, 0] for k in p.GROUPS]),
        "cut_loss": compare(
            [changes[k][:, 0] - changes["cut_" + k][:, 0] for k in p.GROUPS]
        ),
    }


def report(out, module=p, frozen=FROZEN):
    rows, scores, proj = raw(out, module, frozen)
    gaps, wins = grid.counts(rows, scores)
    cells = {}
    for e, end in enumerate(grid.route.ENDINGS):
        a, b = evaluate(proj, e), evaluate(gaps, e)
        via = pathway(gaps, e)
        ok = (
            a["passed"]["loss"]
            and b["passed"]["loss"]
            and all(x["passes"] for x in via.values())
        )
        cells[end] = {"projection": a, "score": b, "route": via, "supported": ok}
    passed = {
        tag: {
            k: sum(cell[tag]["passed"][k] for cell in cells.values())
            for k in ("loss", "specific")
        }
        for tag in ("projection", "score")
    }
    return {
        "rules": frozen,
        "scores": lab_plan.digest(scores),
        "positions": grid.position_counts(wins),
        "cells": cells,
        "passed": passed,
        "route": sum(cell["supported"] for cell in cells.values()),
    }


if __name__ == "__main__":
    grid.p.basis.prior.cli.main(p.NAME, report)
