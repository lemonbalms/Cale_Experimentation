"""Build an offline aggregate reader with local, source-reversal examples."""

import json

from experiments.cale import full
from experiments.cale import pivot_crossroads as p
from experiments.cale.causal_stats import check


def compact(raw):
    check(
        raw["arms"] == list(p.ARMS)
        and len(raw["contexts"]) == 2
        and raw["count"] == 544,
        "coverage",
    )
    groups = []
    all_pass = []
    for c in raw["contexts"]:
        decisions = c["decisions"]
        check(set(decisions) == set(p.ARMS), "arm order")
        g = {
            "eligible": c["eligible"],
            "events": {},
            "cases": c["cases"],
            "rivalTies": c["rivalTies"],
        }
        for k, d in decisions.items():
            check(
                d["won"] == decisions["native"]["won"] + d["gained"] - d["lost"],
                "balance",
            )
            if "." in k:
                lead = decisions[k.split(".")[0] + ".source"]
                check(
                    d["shared"] <= min(d["reverse"], lead["reverse"])
                    and d.get("mediated", 0) <= d["shared"],
                    "sharing",
                )
            g["events"][k] = {
                x: d[x]
                for x in (
                    "won",
                    "gained",
                    "lost",
                    "ties",
                    "reverse",
                    "shared",
                    "mediated",
                    "asymmetric",
                )
                if x in d
            }
        for t in c["cases"]:
            w = t["letters"]
            check(
                len(w) == 6
                and w.isascii()
                and w.isalpha()
                and w.isupper()
                and w[t["indices"][2] * 5] == t["target"]
                and all(type(v) is int for pair in t["winners"] for v in pair),
                "example",
            )
        for s in p.SITES:
            check(
                sum(t["source"] == s for t in c["cases"])
                == decisions[s + ".source"]["reverse"],
                "examples",
            )
        for m in ("near", "far", "rival"):
            t = c[m]
            check(set(t["values"]) == set(p.ARMS), "metrics")
            g[m] = {
                k: [v["value"], v["loss"], v["interval"], v["lossInterval"]]
                for k, v in t["values"].items()
            }
            if m == "rival":
                continue
            passed = set(t["passed"])
            check(
                len(t["tests"]) == 136
                and passed
                == {
                    key
                    for key, lost in t["failed"].items()
                    if not lost and c["eligible"]
                },
                "criteria",
            )
            all_pass.append(passed)
            g[m + "Pass"] = sorted(passed)
        groups.append(g)
    check(sorted(set.intersection(*all_pass)) == raw["passed"], "all panels")
    return {"arms": p.ARMS, "groups": groups, "passed": raw["passed"]}


def render(raw):
    page = (p.ROOT / "pivot-crossroads.html.in").read_text()
    check(page.count("__DATA__") == 1, "template")
    return page.replace(
        "__DATA__",
        json.dumps(
            compact(raw), ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).replace("<", "\\u003c"),
    )


if __name__ == "__main__":
    full.atomic(
        p.ROOT / "pivot-crossroads.html",
        render(json.loads((p.ROOT / "pivot-crossroads.json").read_bytes())),
    )
