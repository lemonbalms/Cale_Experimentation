"""Measure transmission via the post-L23 row and freeze proposals, not findings."""

from experiments.cale import causal_conduit as p
from experiments.cale import causal_gate_report as gate
from experiments.cale import causal_mirror_report as mirror
from experiments.cale import causal_project_report as project
from experiments.cale import causal_seam_report as seam
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

FROZEN = "dc2955db16d2bb6d1a55eecff6ea2723d2433445d43f5d1ce323c20ae990eb2d"


def read(out, experiment, frozen, errors=()):
    rows, scores = gate.read_trials(out, experiment, frozen)
    check(scores["send"] == scores["restore"], "relay reconstruction")
    worst = 0.0
    logs = []
    for i in experiment.weight.order.SHARDS:
        ds = preflight.read(out / f"part-{i}.json")["diagnostics"]
        b = [r for r in rows if r["block"] % 3 == int(i)]
        check([x for d in ds for x in d["ids"]] == [r["id"] for r in b], "order")
        for j, d in enumerate(ds):
            size = getattr(experiment, "BATCH", 4)
            check(
                len(d["ids"]) == size
                and d["offsets"]
                == [
                    [23, 26, 36, 55, 79, 92]
                    if r["style"] < 2
                    else [23, 26, 37, 56, 80, 93]
                    for r in b[j * size : (j + 1) * size]
                ],
                "sites",
            )
            for name in ("source", "ctrl", *errors):
                v = d[name + "_error"]
                check(len(v) == size and all(0 <= x < 0.03 for x in v), "control")
                worst = max(worst, max(v))
            logs.append(d)
    return (
        rows,
        scores,
        logs,
        {"rules": frozen, "scores": lab_plan.digest(scores), "worst": worst},
    )


def view(rows, scores, ending):
    conditions = []
    for j in (0, 1):
        b = [r for r in rows if r["style"] == 2 * ending + j]
        check([r["block"] for r in b] == list(range(48)), "unmatched order")
        m = {k: mirror.metric(b, s) for k, s in scores.items()}
        w = {k: seam.winners(b, s) for k, s in scores.items()}
        x = {k: (1 - 2 * j) * (v - m["base"]) for k, v in m.items()}
        conditions.append((m, x, w))
    a, b = conditions
    behavior = mirror.evidence(
        {
            "gap": b[0]["base"] - a[0]["base"],
            "accuracy": b[2]["base"][0].astype(float) - a[2]["base"][0],
        }
    )
    result = []
    for _, x, w in conditions:
        link = mirror.evidence(
            {
                "send": x["send"],
                "net": x["send"] - abs(x["rotated"]),
                "relay": x["relay"],
                "relay_net": x["relay"] - abs(x["ctrl"]),
                "loss": x["send"] - x["drop"],
            }
        )
        result.append(
            {
                "link": link,
                "strict": {k: [int(z.sum()) for z in v] for k, v in w.items()},
            }
        )
    return {
        "baseline": behavior,
        "cells": result,
        "passes": behavior["passes"] and all(c["link"]["passes"] for c in result),
    }, [x for _, x, _ in conditions]


def summaries(rows, scores, metric):
    both = {}
    for ending, label in enumerate(("find", "choose")):
        a, shifts = view(rows, scores, ending)
        for x, c in zip(shifts, a["cells"], strict=True):
            c["tests"] = metric(x)
        both[label] = a
    return both


def rank(cells):
    scores = {
        k: min(min(t["tests"][k]) for a in cells.values() for t in a["cells"])
        for k in p.CELLS
    }
    ordered = {
        s: sorted((k for k in scores if k.startswith(s)), key=lambda k: (-scores[k], k))
        for s in ("attn", "moe")
    }
    return scores, ordered


def report(out):
    rows, scores, _, meta = read(out, p, FROZEN)
    check(
        scores["put_state23"] == scores["relay"]
        and scores["hold_state23"] == scores["base"],
        "identity",
    )

    def metric(x):
        return {
            k: [
                float(x["put_" + k].mean()),
                float((x["relay"] - x["hold_" + k]).mean()),
            ]
            for k in p.CELLS
        }

    cells = summaries(rows, scores, metric)
    minima, order = rank(cells)
    return meta | cells | {"minima": minima, "order": order}


if __name__ == "__main__":
    project.main(p.NAME, report)
