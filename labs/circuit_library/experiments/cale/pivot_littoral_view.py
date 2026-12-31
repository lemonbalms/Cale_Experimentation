"""Build a standalone Korean explorer with cross-checked aggregate values only."""

import json
from math import isclose

from experiments.cale import full, lab_plan
from experiments.cale import pivot_littoral as p
from experiments.cale import pivot_littoral_basis as b
from experiments.cale.causal_stats import check


def pack(row, summary, stage, head):
    h = str(head)
    s = summary[stage][h]
    cells = [r[stage][h] for r in row]
    for k, v in s["verdict"].items():
        check(v == sum(cell["verdict"][k] for cell in cells), "gate count")
    for k, v in s["flips"].items():
        check(v == sum(cell["flips"][k] for cell in cells), "flip count")
    keys = [
        "wholeBefore",
        "wholeAfter",
        "whole",
        "gate",
        *(
            f"{r}.{kind}.{site}"
            for r in p.MODES
            for kind in ("put", "back")
            for site in p.REGIONS
        ),
        *(f"map.{k}.{v}" for k in p.GROUPS for v in p.GROUPS),
    ]
    ci = {k: s["ci"][k] for k in keys}
    for k, (lo, value, hi) in ci.items():
        check(
            lo <= hi
            and isclose(
                sum(t["means"][k] for t in cells) / 16,
                value,
                abs_tol=1e-8,
                rel_tol=1e-8,
            ),
            "condition means",
        )
    result = {"ci": ci, "verdict": s["verdict"], "flips": s["flips"]}
    if stage in p.READS:
        y = summary[stage]["events"]
        arms = ["native", p.arm(head, 1, 0, "all", "all")]
        for name in arms:
            check(
                all(
                    sum(c[stage]["events"][name][k] for c in row) == n
                    for k, n in y[name].items()
                ),
                "answer",
            )
        result["answers"] = [y[k] for k in arms]
        result["recovery"] = s["recovery"]
        for role in p.MODES:
            for site in p.REGIONS:
                key = role + "." + site
                z = s["recovery"][key]
                check(
                    z["lost"] == y[arms[1]]["lost"]
                    and z["both"] <= z["back"] <= z["lost"]
                    and all(
                        sum(c["recovery"][key][k] for c in cells) == n
                        for k, n in z.items()
                    ),
                    "recovery",
                )
    return result


def payload(doc, extra):
    check(
        len(doc["rows"]) == 48
        and len(doc["summary"]) == 3
        and doc["spec"] == p.spec()
        and extra["hashes"] == doc["hashes"]
        and extra["plan"] == lab_plan.digest(b.PLAN),
        "report binding",
    )
    groups = []
    for c, summary in enumerate(doc["summary"]):
        rows = [row for row in doc["rows"] if row["context"] == c]
        check(
            len(rows) == 16
            and summary["eligible"] == sum(row["eligible"] for row in rows),
            "panels",
        )
        item = {
            s: {str(h): pack(rows, summary, s, h) for h in p.HEADS} for s in p.STAGES
        }
        item.update(
            eligible=summary["eligible"],
            paired=summary["paired"],
            changed=summary["changed"],
        )
        groups.append(item)
    screen = {}
    for record in extra["screens"]:
        h, s = record["head"], record["stage"]
        check(
            h in ("6", "7")
            and s in b.READS
            and len(record["panels"]) == 3
            and h + s not in screen,
            "order",
        )
        for c, panel in enumerate(record["panels"]):
            check(
                abs(panel["whole"]["observed"] - groups[c][s][h]["ci"]["whole"][1])
                < 1e-8
                and len(panel["terms"]) == 64
                and abs(sum(panel["terms"]) - panel["whole"]["predicted"]) < 1e-7,
                "reconstruction",
            )
        screen[h + s] = record
    check(len(screen) == 4, "panels")
    return {"groups": groups, "screen": screen, "positions": list(b.POSITIONS)}


def render(data):
    template = (p.ROOT / "pivot-littoral.html.in").read_text()
    check(template.count("__DATA__") == 1, "placeholder")
    body = json.dumps(
        data, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
    )
    return template.replace("__DATA__", body.replace("<", "\\u003c"))


if __name__ == "__main__":
    report, screen = [
        json.loads((p.ROOT / ("pivot-littoral" + s + ".json")).read_bytes())
        for s in ("", "-screen")
    ]
    full.atomic(p.ROOT / "pivot-littoral.html", render(payload(report, screen)))
