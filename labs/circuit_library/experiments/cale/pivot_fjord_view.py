"""A standalone four-switch reader for paired gaps, component tests and restores."""

import json

from experiments.cale import full
from experiments.cale import pivot_fjord as p
from experiments.cale.causal_stats import check


def payload(doc):
    check(
        doc["spec"] == p.spec() and len(doc["rows"]) == 48 and len(doc["summary"]) == 3,
        "design",
    )
    panels = []
    for c, s in enumerate(doc["summary"]):
        d = {"ci": s["ci"], "eligible": s["eligible"], "cells": []}
        for r in p.READS:
            v = s[r]
            grid = {}
            for h in p.HEADS:
                grid[str(h)] = [
                    [
                        s["ci"][r + "." + p.arm(h, m)][1],
                        *[
                            v["events"][p.arm(h, m)][key]
                            for key in ("wins", "lost", "gained", "ties")
                        ],
                    ]
                    for m in range(16)
                ]
                check(
                    abs(
                        sum(s["ci"][r + "." + str(h) + k][1] for k in p.PARTS)
                        - grid[str(h)][15][0]
                    )
                    < 1e-7,
                    "decomposition",
                )
            d[r] = {
                **{k: v[k] for k in ("counts", "verdict", "recovery")},
                "grid": grid,
            }
        panels.append(d)
    for n, v in enumerate(doc["rows"]):
        i, z = divmod(n, 2)
        b, c, w, q = p.indices(i)
        check(
            (v["row"], v["placement"], v["block"], v["context"]) == (i, z, b + 1, c)
            and v["code"] == p.CODES[c][z]
            and v["word"] == p.LABELS[w]
            and v["cue"] == ("first", "last")[q],
            "cell order",
        )
        cell = {k: v[k] for k in ("block", "code", "word", "cue", "eligible")}
        cell["quarters"] = v["original"]["quarters"]
        for r in p.READS:
            cell[r] = {
                str(h): [
                    [v[r]["means"][p.arm(h, m)], v[r]["events"][p.arm(h, m)]["wins"]]
                    for m in range(16)
                ]
                for h in p.HEADS
            }
        panels[c]["cells"].append(cell)
    for panel in panels:
        check(
            len(panel["cells"]) == 16
            and sum(x["eligible"] for x in panel["cells"]) == panel["eligible"],
            "eligibility",
        )
        for r in p.READS:
            for h in ("7", "6"):
                for m, (gap, wins, *_) in enumerate(panel[r]["grid"][h]):
                    pairs = [x[r][h][m] for x in panel["cells"]]
                    check(
                        sum(x[1] for x in pairs) == wins
                        and abs(sum(x[0] for x in pairs) / 16 - gap) < 1e-7,
                        "cell sum",
                    )
    return panels


def render(root=p.ROOT):
    template = (root / "pivot-fjord.html.in").read_text()
    check(template.count("__DATA__") == 1, "template")
    data = payload(json.loads((root / "pivot-fjord.json").read_bytes()))
    encoded = json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    return template.replace("__DATA__", encoded)


if __name__ == "__main__":
    full.atomic(p.ROOT / "pivot-fjord.html", render())
