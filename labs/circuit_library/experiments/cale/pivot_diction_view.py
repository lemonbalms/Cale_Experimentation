"""Offline walkthrough of per-block transfers and ranked counterexamples."""

import json
import math

from experiments.cale import full
from experiments.cale import pivot_diction as p
from experiments.cale import pivot_diction_report as r
from experiments.cale.causal_stats import check


def prepare(doc):
    check(len(doc["rows"]) == 24 and doc["tails"] == p.TAILS, "coverage")
    items = []
    for i, row in enumerate(doc["rows"]):
        j, b, c, q = [row[k] for k in ("context", "block", "panel", "cue")]
        check(i == 12 * j + 6 * b + 2 * c + q, "pair order")
        cell = {"panel": c, "block": b, "cue": q, "context": j, "valid": row["valid"]}
        for s in p.STAGES:
            info = row["results"][0][s + ".lead"]
            tests = info["tests"]
            means = {k: v["positive"]["mean"] for k, v in tests.items()}
            check(
                abs(sum(means["phi." + f] for f in p.FACTORS) - means["shift"]) < 1e-8
                and abs(means["positive"] + means["negative"] - means["home"]) < 1e-8,
                "sum",
            )
            cell[s] = {
                "gates": info["gates"],
                "values": means,
                "pass": [k for k, v in tests.items() if v["positive"]["passed"]],
            }
        cases = []
        edits = []
        for z, order in enumerate(row["orders"]):
            for w, candidates in enumerate(order["cases"]):
                counts = order["events"][w]["live"]
                check(
                    sum(not e["scores"]["swap"][4] for e in candidates)
                    == counts["lost"]
                    and len(candidates) == counts["lost"] + counts["late.new"],
                    "losses",
                )
                for s in p.RESTORE:
                    check(
                        sum(
                            not e["scores"]["swap"][4] and e["scores"][s][4]
                            for e in candidates
                        )
                        == counts[s + ".won"],
                        "rescues",
                    )
                cases.extend(dict(e, z=z, w=w) for e in candidates)
                edits.append(counts)
        cell.update(
            cases=cases,
            events=r.core.add_fields(edits),
            common=sum(x["common"] for x in row["orders"]),
        )
        items.append(cell)
    primary = [c for c in items if c["panel"] != 1]
    ref = doc["primary"]
    check(
        r.core.add_fields([c["events"] for c in primary]) == ref["live"], "event totals"
    )
    for s in p.STAGES:
        check(
            r.core.add_fields([c[s]["gates"] for c in primary])
            == ref[s + ".lead"]["gates"],
            "transfer totals",
        )
    n = 2 * 12 * 2 * 96
    path = {
        i: [(int(t[0][k]), math.sqrt(t[1][k] / n)) for t in doc["probe"]]
        for k, i in enumerate(p.WATCH)
    }
    check(len(path[17]) == 36 and not any(v[0] for v in path[17]), "control")
    return {
        "items": items,
        "masks": [m for m in p.MASKS if m not in ("home", p.FULL)],
        "positions": path,
        "frames": p.FRAMES,
        "n": n,
        "factors": p.FACTORS,
    }


def render(data):
    src = (p.ROOT / "pivot-diction.html.in").read_text()
    check(src.count("__DATA__") == 1, "payload")
    return src.replace(
        "__DATA__",
        json.dumps(
            data,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).replace("<", "\\u003c"),
    )


if __name__ == "__main__":
    doc = json.loads((p.ROOT / "pivot-diction.json").read_text())
    full.atomic(p.ROOT / "pivot-diction.html", render(prepare(doc)))
