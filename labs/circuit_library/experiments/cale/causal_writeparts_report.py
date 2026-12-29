"""Evaluate expert-output and stream-gain counterfactuals with precommitted tests."""

import numpy as np

from experiments.cale import axis_results as a
from experiments.cale import causal_headjoint_report as parent
from experiments.cale import causal_writeparts as p
from experiments.cale import lab_plan, preflight
from experiments.cale import write_contrasts as c
from experiments.cale.causal_stats import check

FROZEN = "2d1808516a7365b889a895ded1c906ca71ef6a6b796e9c08ea893bdb8a6ae0ec"
grid = a.grid


def verify_parents(out):
    for name, signature in p.PARENTS.items():
        record = preflight.read(out.parent / name / "report.json")
        verify = record["passed"]["signal"]["four"]
        check(
            lab_plan.digest(record) == signature
            and verify["loss"] == verify["amplification"] == 2,
            "parent criteria",
        )
        for i in range(3):
            actual = preflight.read(out / f"part-{i}.json")["groups"]
            # Compare the same GPU reduction to its saved GPU counterpart. The
            # previous report instead combines per-head lengths via math.hypot.
            prior = preflight.read(out.parent / name / f"part-{i}.json")
            check(actual == prior["groups"], "changed projection norms")
    check(parent.provenance(out) == record["sizes"], "different norm reconstruction")


def diagnostics(blocks, rows):
    check(len(blocks) == 192, "batch count")
    ideal = {k: {} for k in ("base", *p.CELLS)}
    for b in blocks:
        check(
            set(b["unrounded"]) == set(ideal)
            and set(b["edges"]) == set(p.EDGES)
            and set(b["stream"]) == set(p.SETS),
            "record labels",
        )
        for k, u in b["unrounded"].items():
            check(len(u) == 4 and np.isfinite(u).all(), "unrounded readout")
            ideal[k].update(zip(b["ids"], u, strict=True))
    byid = a.by_id(ideal, rows)

    def read(*keys):
        def item(b):
            for key in keys:
                b = b[key]
            return b

        v = np.array([item(b) for b in blocks])
        check(v.shape == (192, 4) and np.isfinite(v).all(), "invalid trace")
        return v

    stream = {}
    for k in p.SETS:
        v = {
            s: read("stream", k, s)
            for s in ("gate_change", "value_change", "gate_changes", "incoming")
        }
        check(
            ((v["gate_changes"] >= 0) & (v["gate_changes"] <= 172)).all()
            and all((v[x] >= 0).all() for x in ("gate_change", "value_change")),
            "invalid coordinates",
        )
        check(
            np.array_equal(v["gate_change"] == 0, v["gate_changes"] == 0), "gate count"
        )
        stream[k] = {s: a.describe(u) for s, u in v.items()}
    info = {}
    for name, (x, y) in p.EDGES.items():
        vec = {
            k: read("edges", name, k)
            for k in ("actual", "intended", "error", "ideal", "projected")
        }
        for tag, key in (("projection", "projected"), ("unrounded", "ideal")):
            delta = read(tag, p.cell(y)) - read(tag, p.cell(x))
            check(
                np.allclose(delta, vec[key], rtol=0, atol=1e-10),
                "projection difference",
            )
        check(
            (abs(vec["actual"] - vec["intended"]) <= vec["error"] + 1e-9).all()
            and (vec["error"] <= vec["actual"] + vec["intended"] + 1e-9).all(),
            "length bounds",
        )
        d = {k: a.describe(v) for k, v in vec.items()}
        d["zero_count"] = int((vec["actual"] == 0).sum())
        d["projection_error"] = a.describe(abs(vec["projected"] - vec["ideal"]))
        for r in p.ROT:
            u = {k: read("edges", name, r, k) for k in ("error", "cos", "fixed")}
            check(
                (abs(u["error"]) <= 1e-9).all()
                and (abs(u["cos"]) <= 1 + 1e-9).all()
                and ((u["fixed"] >= 0) & (u["fixed"] <= 1 + 1e-9)).all(),
                "rotation integrity",
            )
            d[r] = {k: a.describe(v) for k, v in u.items()}
        info[name] = d
    return byid, stream, info


def report(out, module=p, frozen=FROZEN):
    verify_parents(out)
    rows, z, proj, logs = a.raw(out, module, frozen, arms=p.ARMS, replays=p.REPLAYS)
    ideal, stream, info = diagnostics(logs, rows)
    gap, wins = grid.counts(rows, z)
    measures = {
        "signal": proj,
        "unrounded": ideal,
        "score": gap,
        "winner": a.winner_values(wins),
    }
    cells = {
        k: {
            end: c.evaluate(v, e, proj if k == "unrounded" else None)
            for e, end in enumerate(grid.route.ENDINGS)
        }
        for k, v in measures.items()
    }
    return {
        "rules": frozen,
        "scores": lab_plan.digest(z),
        "stream": stream,
        "edges": info,
        "positions": grid.position_counts(wins),
        "movements": a.shifts(wins),
        "averages": {
            k: {key: x.mean(0).tolist() for key, x in v.items()}
            for k, v in measures.items()
        },
        "cells": cells,
        "passed": c.confirm(cells),
    }


if __name__ == "__main__":
    grid.p.basis.prior.cli.main(p.NAME, report)
