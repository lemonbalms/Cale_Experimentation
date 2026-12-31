"""Export checked, offline summaries of the simultaneous interventions."""

import json
from math import isclose

from experiments.cale import full
from experiments.cale import pivot_newline as p
from experiments.cale.causal_stats import check

ORDER = ("late", "user", "assistant", "early", "markers", "border", "active")


def near(a, b):
    return isclose(a, b, abs_tol=1e-8, rel_tol=1e-8)


def average(values):
    return sum(values) / len(values)


def pack(rows, summary, stage, h):
    s = summary[stage][str(h)]
    cells = [r[stage][str(h)] for r in rows]
    for k, n in s["verdict"].items():
        check(n == sum(x["verdict"][k] for x in cells), "gates")
    keys = [
        "whole",
        *(
            r + "." + edit + "." + site
            for r in p.MODES
            for edit in ("put", "back")
            for site in ORDER
        ),
    ]
    ci = {k: s["ci"][k] for k in keys}
    for k, (lo, value, hi) in ci.items():
        check(lo <= hi and near(average([c["means"][k] for c in cells]), value), "mean")
    fits = {}
    detail = {}
    for role in p.MODES:
        detail[role] = []
        for r, x in zip(rows, cells, strict=True):
            v = x["verdict"]
            flags = [v["reversal"], v[role + ".path.active"], v[role + ".late"]]
            for gate in ("half.late", "over.late.early", "over.late.markers"):
                flags.append(
                    all(
                        x["tests"][role + "." + edit + "." + gate]["positive"]["passed"]
                        for edit in ("put", "back")
                    )
                )
            check(all(flags) == v[role + ".confirmed"], "site decision")
            detail[role].append(
                {
                    "block": r["block"],
                    "code": r["code"],
                    "word": r["word"],
                    "cue": r["cue"],
                    "flags": flags,
                    "values": [
                        x["means"][role + "." + op + "." + pos]
                        for op in ("put", "back")
                        for pos in ("user", "assistant", "late")
                    ],
                }
            )
        y = s["fit"][role + ".put"]
        check(
            near(y["sumToJoint"]["observed"], ci[role + ".put.late"][1])
            and near(
                y["sumToJoint"]["predicted"],
                sum(ci[role + ".put." + a][1] for a in p.GROUPS),
            )
            and near(y["jointToWhole"]["observed"], ci["whole"][1]),
            "fit",
        )
        fits[role] = {k: v["relative"] for k, v in y.items()}
    paired = s["wording"]
    for k, n in paired["positive"].items():
        check(
            n == sum(r["tests"][k]["positive"]["passed"] for r in paired["rows"]),
            "paired",
        )
    result = {
        "ci": ci,
        "verdict": s["verdict"],
        "fit": fits,
        "cells": detail,
        "paired": {k: paired[k] for k in ("ci", "positive")},
    }
    if stage in p.READS:
        events = summary[stage]["events"]
        names = ["native", p.arm(h, 1, 0, "all", "all")]
        for name in names:
            for k, n in events[name].items():
                check(sum(r[stage]["events"][name][k] for r in rows) == n, "answers")
        for k, record in s["recovery"].items():
            check(
                record["lost"] == events[names[1]]["lost"]
                and record["both"] <= record["back"] <= record["lost"]
                and all(
                    n == sum(x["recovery"][k][t] for x in cells)
                    for t, n in record.items()
                ),
                "recovery",
            )
        result.update(
            answers=[events[name] for name in names],
            recovery=s["recovery"],
            gaps=[summary[stage]["scores"][k][1] for k in names],
        )
    return result


def payload(doc):
    check(
        doc["spec"] == p.spec()
        and doc["tails"] == [p.TAILS, p.PAIR_TAILS]
        and len(doc["summary"]) == 3,
        "plan",
    )
    check(
        [(r["row"], r["placement"]) for r in doc["rows"]]
        == [divmod(i, 2) for i in range(48)],
        "order",
    )
    data = []
    for c, summary in enumerate(doc["summary"]):
        rows = [r for r in doc["rows"] if r["context"] == c]
        check(
            len(rows) == 16 and summary["eligible"] == sum(r["eligible"] for r in rows),
            "panel",
        )
        entry = {
            stage: {str(h): pack(rows, summary, stage, h) for h in p.HEADS}
            for stage in p.STAGES
        }
        entry["eligible"] = summary["eligible"]
        data.append(entry)
    return data


def render(data):
    page = (p.ROOT / "pivot-newline.html.in").read_text()
    check(page.count("__DATA__") == 1, "placeholder")
    body = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return page.replace("__DATA__", body.replace("<", "\\u003c"))


if __name__ == "__main__":
    doc = json.loads((p.ROOT / "pivot-newline.json").read_bytes())
    full.atomic(p.ROOT / "pivot-newline.html", render(payload(doc)))
