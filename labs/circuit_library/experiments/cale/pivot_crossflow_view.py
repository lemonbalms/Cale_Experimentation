"""Export native aggregate gaps, matched control effects and transport matrices."""

import json

from experiments.cale import full
from experiments.cale import pivot_crossflow as p
from experiments.cale import pivot_crossflow_limits as limits
from experiments.cale.causal_stats import check

ARMS = (
    "native",
    "swap",
    "value",
    "gain",
    "put22",
    "hold22",
    "cue",
    "betweenR",
    "betweenL",
    "withinR",
    "withinL",
    "jointR",
    "jointL",
)


def payload(doc):
    check(
        len(doc["rows"]) == 96 and doc["spec"] == p.spec() and len(doc["summary"]) == 3,
        "design",
    )
    cells = []
    for n, row in enumerate(doc["rows"]):
        i, z = divmod(n, 2)
        b, c, f, _ = p.indices(i)
        check(
            (row["row"], row["placement"], row["block"], row["context"])
            == (i, z, b + 1, c)
            and row["code"] == p.CODES[c][z]
            and row["word"] == p.LABELS[f]
            and row["cue"] == p.CUE[p.position(i)][0],
            "label mismatch",
        )
        entry = {k: row[k] for k in ("code", "word", "cue", "eligible")}
        for read in p.READS:
            detail = row[read]["native"]
            h = {
                k: [
                    detail["means"][k],
                    *[row[read]["events"][k][a] for a in ("wins", "lost", "gained")],
                ]
                for k in ARMS
            }
            entry[read] = {
                "arms": h,
                "verdict": detail["verdict"],
                "total": detail["tests"]["total"]["negative"]["passed"],
                "within": detail["tests"]["withinOnly"]["negative"]["passed"],
            }
        cells.append(entry)
    summary = []
    for c, u in enumerate(doc["summary"]):
        item = {"span": u["span"]}
        for read in p.READS:
            data = u[read]["native"]
            rec = {
                "effects": {
                    k: data["ci"][k]
                    for k in (
                        "swap",
                        "value",
                        "gain",
                        "put22",
                        "between",
                        "within",
                        "joint",
                    )
                },
                "cells": data["cells"],
                "wording": data["wording"],
                "blocks": [],
            }
            for b, m in enumerate(data["blocks"]):
                check(
                    len(m["matrix"]) == 4 and all(len(v) == 4 for v in m["matrix"]),
                    "matrix",
                )
                for f in range(4):
                    start = 48 * b + 16 * c + 4 * f
                    avg = (
                        sum(
                            cells[j][read]["arms"]["put22"][0]
                            for j in range(start, start + 4)
                        )
                        / 4
                    )
                    check(abs(avg - m["matrix"][f][f]) < 1e-7, "self transfer")
                rec["blocks"].append(
                    {k: m[k] for k in ("matrix", "verdict", "transport")}
                )
            item[read] = rec
        summary.append(item)
    return {"summary": summary, "cells": cells, "labels": p.LABELS}


def render(root=p.ROOT):
    doc = json.loads((root / "pivot-crossflow.json").read_bytes())
    data = payload(doc)
    data["limits"] = limits.inspect(root, doc)
    template = (root / "pivot-crossflow.html.in").read_text()
    check(template.count("__DATA__") == 1, "template")
    encoded = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    return template.replace("__DATA__", encoded)


if __name__ == "__main__":
    full.atomic(p.ROOT / "pivot-crossflow.html", render())
