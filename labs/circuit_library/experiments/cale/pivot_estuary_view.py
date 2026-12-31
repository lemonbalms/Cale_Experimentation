"""Export an offline comparison of signed transport and exact head recombinations."""

import json

from experiments.cale import full
from experiments.cale import pivot_estuary as p
from experiments.cale import pivot_estuary_report as report
from experiments.cale.causal_stats import check


def payload(doc):
    check(
        len(doc["rows"]) == 48
        and len(doc["originals"]) == 112
        and len(doc["summary"]) == 3
        and doc["spec"] == p.spec(),
        "design",
    )
    panels = []
    for c, group in enumerate(doc["summary"]):
        panel = {"cells": [], "ci": group["ci"], "eligible": group["eligible"]}
        for read in p.READS:
            d = group[read]
            panel[read] = {k: d[k] for k in ("verdict", "counts", "recovery")}
            panel[read]["wins"] = {
                k: d["events"][k]["wins"] for k in report.NATIVE_NAMES
            }
        panels.append(panel)
    for n, r in enumerate(doc["rows"]):
        i, z = divmod(n, 2)
        b, c, w, q = p.indices(i)
        check(
            (r["row"], r["placement"], r["block"], r["context"]) == (i, z, b + 1, c)
            and r["code"] == p.CODES[c][z]
            and r["word"] == p.LABELS[w]
            and r["cue"] == ("first", "last")[q],
            "cell order",
        )
        cell = {k: r[k] for k in ("block", "word", "code", "cue", "ready")}
        cell["sources"] = []
        for key in p.SOURCES:
            j = i if key == "home" else p.donor(i, key in ("novel", "novelRev"))
            v = z ^ (key in ("reversed", "novelRev"))
            orig = [doc["originals"][2 * (j ^ t) + v] for t in (0, 1)]
            check(
                r["ready"][key] == (r["ready"]["home"] and all(o["ok"] for o in orig)),
                "source readiness",
            )
            cell["sources"].append(
                {
                    "code": p.CODES[p.indices(j)[1]][v],
                    "ok": all(o["ok"] for o in orig),
                    "hits": [o["outcomes"]["right"] for o in orig],
                    "alignment": r["geometry"][key].get("alignment"),
                }
            )
        for read in p.READS:
            v = r[read]
            cell[read] = {
                "means": v["means"],
                "wins": {k: v["events"][k]["wins"] for k in report.NATIVE_NAMES},
                "tests": {
                    k: {
                        bar: [t[bar][s]["passed"] for s in report.DIRECTIONS]
                        for bar in p.BARS
                    }
                    for k, t in v["tests"].items()
                },
            }
        panels[c]["cells"].append(cell)
    for panel in panels:
        check(len(panel["cells"]) == 16, "panel")
        for read in p.READS:
            for k in p.CONTRASTS:
                a = sum(x[read]["means"][k] for x in panel["cells"]) / 16
                check(abs(a - panel["ci"][read + "." + k][1]) < 1e-7, "aggregate")
                for bar in p.BARS:
                    for j, side in enumerate(report.DIRECTIONS):
                        check(
                            sum(x[read]["tests"][k][bar][j] for x in panel["cells"])
                            == panel[read]["counts"][k][bar][side],
                            "count",
                        )
    return panels


def render(root=p.ROOT):
    template = (root / "pivot-estuary.html.in").read_text()
    check(template.count("__DATA__") == 1, "template")
    data = payload(json.loads((root / "pivot-estuary.json").read_bytes()))
    encoded = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    return template.replace("__DATA__", encoded)


if __name__ == "__main__":
    full.atomic(p.ROOT / "pivot-estuary.html", render())
