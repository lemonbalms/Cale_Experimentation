"""Produce an offline view of aggregate factorial contrasts only."""

import json
from math import isclose

from experiments.cale import pivot_hyssop as p
from experiments.cale.causal_stats import check


def frame(row):
    delta = row["delta"]
    check(set(delta) == {"p0", *p.SCORES}, "vertices")
    for name, (hi, lo) in p.PAIRS.items():
        check(
            all(
                isclose(a - b, c, abs_tol=1e-12, rel_tol=0)
                for a, b, c in zip(
                    delta[hi], delta[lo], row["means"][name], strict=True
                )
            ),
            "path closure",
        )
    for k, (a, b, c, d) in p.COMBOS.items():
        check(
            all(
                isclose(i - j - r + s, t, abs_tol=1e-12, rel_tol=0)
                for i, j, r, s, t in zip(
                    delta[a], delta[b], delta[c], delta[d], row["means"][k], strict=True
                )
            ),
            "interaction closure",
        )
    for k, values in delta.items():
        a = row["matrix"][k]
        check(sum(map(sum, a)) == 96 and sum(a[0]) == sum(row["wins"]), "matrix sum")
        check(
            abs(values[3] * 96 - (a[1][0] + a[2][0] - a[0][1] - a[0][2])) < 1e-10,
            "strict change",
        )
    return {k: row[k] for k in ["wins", "delta", "matrix", "means", "match", "paired"]}


def build(d, cases, root=p.ROOT):
    check(
        d["spec"] == json.loads((root / "pivot-hyssop-inputs.json").read_bytes())
        and d["tails"] == p.TAILS
        and len(d["frames"]) == 24,
        "design",
    )
    results = {}
    for context in p.CONTEXTS:
        results[context] = {}
        for panel in ("1", "2", "all"):
            section = cases[context][panel]
            winners = {k: section["transitions"][k] for k in ("dm6", "dm9", "d0")}
            results[context][panel] = {
                **{
                    k: section[k]
                    for k in ("rates", "gains", "totals", "overlap", "pass")
                },
                "winners": winners,
            }
            fs = [
                item
                for k, pair in d["frames"].items()
                if k.split(".")[1] == context and (panel == "all" or panel == k[0])
                for item in pair.values()
            ]
            for code, row in winners.items():
                check(
                    sum(sum(a[0] for a in f["matrix"][code]) for f in fs)
                    == row["wins"],
                    "recovery crosscheck",
                )
    data = json.dumps(
        {
            "frames": {
                k: [frame(pair[z]) for z in "01"] for k, pair in d["frames"].items()
            },
            "cases": results,
            "passing": d["passing"],
        },
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    template = (root / "pivot-hyssop.html.in").read_text()
    check(template.count("__DATA__") == 1 and "<" not in data, "template")
    return template.replace("__DATA__", data)


if __name__ == "__main__":
    print(
        build(
            json.loads((p.ROOT / "pivot-hyssop.json").read_bytes()),
            json.loads((p.ROOT / "pivot-613/cases.json").read_bytes()),
        ),
        end="",
    )
