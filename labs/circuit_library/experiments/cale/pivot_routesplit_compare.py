"""Render two distinct experiments with measured cells only. No external scripts."""

import json
from pathlib import Path

from experiments.cale import pivot_entrysplit_view as entry
from experiments.cale import pivot_routesplit_view as route
from experiments.cale.causal_stats import check

ROOT = Path(__file__).resolve().parent


def pack(first, second):
    check(
        first["eligible"] and first["tests"] == 944 and second["tests"] == 1197,
        "expected studies",
    )
    entry_keys = list(entry.p.MODES)
    summary = {}
    for k in entry_keys:
        nums = entry.totals(first, k)
        summary[k] = [nums[8], nums[9], nums[0], nums[4], entry.span(first, k)]
    result = {}
    for key, label in route.LANG.items():
        q = second["results"][key]
        c = q["behavior"]
        stages = {}
        for formula, name in route.RULE.items():
            s = c["stages"][formula]
            pipeline = []
            for site in route.p.STAGES:
                z = s["rows"][site]
                pipeline.append(
                    [route.SITE[site], z["mae"], z["A"][1:], z["mismatch"][0]]
                )
            groups = [s["groups"][k] for k in ("all", "changed", "reordered", "same")]
            stages[formula] = [
                name,
                pipeline,
                groups,
                route.passes(q, formula + ".fixed>expert@mix"),
                route.passes(q, formula + ".fixed1@mix1"),
            ]
        heads = []
        for k in route.p.PAIRS:
            row = c["heads"][k]
            heads.append(
                [
                    int(k[1:]),
                    row["rescued"][0],
                    row["cleanLoss"][0],
                    row["new"][0],
                    route.bounds(q, "D", k),
                    row["worst"],
                ]
            )
        result[key] = [label, c["correct"], c["cases"], heads, stages, q["eligible"]]
    return [first["changes"], summary, result]


def render(a, b, template):
    check(template.count("__MEASURED__") == 1, "template")
    values = json.dumps(
        pack(a, b), allow_nan=False, ensure_ascii=False, separators=(",", ":")
    )
    return template.replace("__MEASURED__", values.replace("<", "\\u003c"))


if __name__ == "__main__":
    a, b = [
        json.loads((ROOT / f"pivot-{k}.json").read_text())
        for k in ("entrysplit", "routesplit")
    ]
    out = ROOT / "pivot-routesplit-compare.html"
    out.write_text(render(a, b, out.with_suffix(".html.in").read_text()))
