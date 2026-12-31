"""Validate and embed only the entries needed by an offline paired reader."""

import json

from experiments.cale import full
from experiments.cale import pivot_neighbor as p
from experiments.cale import pivot_neighbor_verify as verify
from experiments.cale.causal_stats import check


def prepare(report, rivals):
    groups = []
    names = p.DIRECT + p.PATHS[2:]
    check([row["context"] for row in report["contexts"]] == [0, 1], "backgrounds")
    for row, extras in zip(report["contexts"], rivals["contexts"], strict=True):
        m = row["main"]
        cases = row["examples"]
        base = m["arms"]["native"]
        check(base["asymmetric"] == len(cases) and set(m["arms"]) == set(names), "rows")
        check(len({tuple(c["indices"]) for c in cases}) == len(cases), "independence")
        for c, d in zip(cases, extras["cases"], strict=True):
            check(
                c["indices"] == d["indices"] and set(d["gap"]) == set(p.PATHS),
                "rival order",
            )
            c["fixed"] = d
            check(
                len(c["letters"]) == 6
                and c["target"] == c["letters"][5 * c["indices"][2]]
                and sum(c["arms"]["native"]["strict"]) == 1
                and set(c["arms"]) == set(names),
                "case",
            )
        flags = {
            k: [
                c["arms"][k]["strict"] == c["arms"]["native"]["strict"][::-1]
                for c in cases
            ]
            for k in names
        }
        for k, v in m["arms"].items():
            check(
                v["reverse"] == sum(flags[k])
                and v["won"] == base["won"] - v["lost"] + v["gained"],
                "counts",
            )
        for k in p.CUTS:
            d = m["cuts"][k]
            observed = sum(
                late and active and not shut
                for late, active, shut in zip(
                    flags["late"], flags[k + ".only"], flags[k + ".closed"], strict=True
                )
            )
            check(d["both"] == observed, "cut intersection")
        groups.append({"main": m, "cases": cases})
    return {"direct": p.DIRECT, "cuts": list(p.CUTS), "groups": groups}


def render(data):
    template = (p.ROOT / "pivot-neighbor.html.in").read_text()
    check(template.count("__DATA__") == 1, "template")
    return template.replace(
        "__DATA__",
        json.dumps(
            data, separators=(",", ":"), allow_nan=False, ensure_ascii=False
        ).replace("<", "\\u003c"),
    )


if __name__ == "__main__":
    raw = (p.ROOT / "pivot-neighbor.json").read_bytes()
    report = json.loads(raw)
    rivals = json.loads((p.ROOT / "pivot-neighbor-rivals.json").read_bytes())
    check(rivals["source"] == verify.old.sha(raw), "companion")
    full.atomic(p.ROOT / "pivot-neighbor.html", render(prepare(report, rivals)))
