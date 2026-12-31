"""Show exactly which parameter and behavioral tests passed, with no private weights."""

import json
from math import isclose

from experiments.cale import full, lab_plan
from experiments.cale import pivot_alphabet as p
from experiments.cale import pivot_alphabet_verify as verify
from experiments.cale.causal_stats import check


def pack(doc, parent):
    check(
        doc["parent"] == parent["hashes"]
        and doc["spec"] == parent["spec"] == p.spec()
        and doc["tails"] == p.TAILS
        and doc["protocol"]["plan"] == lab_plan.digest(p.PLAN)
        and len(doc["rows"]) == 48
        and len(doc["summary"]) == 3,
        "source",
    )
    ops = doc["alphabet"]
    verify.geometry(ops)
    groups = []
    for c, summary in enumerate(doc["summary"]):
        rows = [r for r in doc["rows"] if r["context"] == c]
        gate = parent["summary"][c]["live"]["7"]["verdict"]["value.confirmed"]
        check(
            len(rows) == 16
            and gate == doc["parentPass"][c]
            and sum(r["eligible"] for r in rows) == summary["eligible"],
            "eligibility",
        )
        group = {
            "eligible": summary["eligible"],
            "parent": gate,
            "dose": summary["dose"],
        }
        for stage in p.READS:
            data = summary[stage]
            cells = [r[stage] for r in rows]
            check(
                sum(
                    all(x["judgments"][kind]["confirmed"] for kind in ("put", "back"))
                    for x in cells
                )
                == data["joint"],
                "joint",
            )
            for k, d in data["decisions"].items():
                for key, n in d["passes"].items():
                    check(
                        n
                        == sum(
                            x["judgments"][k]["tests"][key]["positive"]["passed"]
                            for x in cells
                        ),
                        "pass count",
                    )
                check(
                    d["confirmed"]
                    == sum(x["judgments"][k]["confirmed"] for x in cells),
                    "confirmation",
                )
            for k, (lo, value, hi) in data["ci"].items():
                check(
                    lo <= hi
                    and isclose(
                        value,
                        sum(x["means"][k] for x in cells) / 16,
                        rel_tol=1e-8,
                        abs_tol=1e-8,
                    ),
                    "means",
                )
            for edit, record in data["events"].items():
                check(
                    all(
                        sum(x["events"][edit]["native"][key] for x in cells) == n
                        for key, n in record["native"].items()
                    ),
                    "top one",
                )
            group[stage] = data
        groups.append(group)
    return {
        "groups": groups,
        "geometry": {
            k: {s: v[s] for s in ("overlap", "scale", "norm")}
            for k, v in ops["edits"].items()
        },
    }


def render(data):
    page = (p.ROOT / "pivot-alphabet.html.in").read_text()
    check(page.count("__DATA__") == 1, "template")
    body = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return page.replace("__DATA__", body.replace("<", "\\u003c"))


if __name__ == "__main__":
    inputs = [
        json.loads((p.ROOT / f"pivot-{name}.json").read_bytes())
        for name in ("alphabet", "newline")
    ]
    full.atomic(p.ROOT / "pivot-alphabet.html", render(pack(*inputs)))
