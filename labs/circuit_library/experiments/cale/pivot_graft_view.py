"""Bind every synthetic prompt and exact score transition to the offline report."""

import json
from math import isclose

from experiments.cale import full
from experiments.cale import pivot_graft as p
from experiments.cale import pivot_graft_report as report
from experiments.cale import pivot_graft_verify as verify
from experiments.cale.causal_stats import check

ARMS = (
    "native",
    "cut",
    "flip",
    "sameP",
    "sameN",
    "crossP",
    "crossN",
    "novelP",
    "novelN",
)


def point(y, other):
    return [
        y[0] - y[1],
        other[0] - other[1],
        int(y[2]),
        int(y[3]),
        y[4] - y[5],
        int(y[0] == y[4] and y[4] > y[5]),
    ]


def pack(jobs, doc):
    check(doc["tails"] == p.TAILS and len(doc["rows"]) == 48, "incomplete evaluation")
    out = []
    for order, row in enumerate(doc["rows"]):
        i, z = divmod(order, 2)
        check(row["row"] == i and row["placement"] == z, "orientation")
        item = {
            k: row[k]
            for k in (
                "block",
                "context",
                "word",
                "cue",
                "placement",
                "home",
                "transfer",
            )
        }
        item["lists"] = [
            [text[z] for text in triplet]
            for triplet in zip(
                p.words(i), p.words(p.donor(i)), p.words(p.donor(i, True)), strict=True
            )
        ]
        for stage in p.READS:
            records = []
            for index in range(96):
                cell = jobs[index % 3][i]
                k = 2 * (index // 3) + z
                records.append(
                    [point(cell[stage][e][k], cell["novel"][stage][e][k]) for e in ARMS]
                )
            current = row[stage]
            for col, name in enumerate(ARMS):
                vals = [r[col] for r in records]
                check(
                    sum(x[-1] for x in vals) == current["events"][name]["wins"],
                    "strict wins",
                )
                for j, label in enumerate(("gap.", "uv.")):
                    check(
                        isclose(
                            sum(v[j] for v in vals) / 96,
                            current["means"][label + name],
                            abs_tol=1e-8,
                        ),
                        "individual gaps",
                    )
            item[stage] = {
                "scores": records,
                "gates": current["gates"],
                "failed": [
                    k
                    for k, d in current["tests"].items()
                    if not d["positive"]["passed"]
                ],
            }
        out.append(item)
    for panel in range(3):
        group = doc["summary"][panel]
        rows = [row for row in doc["rows"] if row["context"] == panel]
        check(
            len(rows) == 16 and group["transfer"] == sum(r["transfer"] for r in rows),
            "panel count",
        )
        for stage in p.READS:
            s = group[stage]
            for name in report.GROUPS:
                check(
                    s["gates"][name] == sum(r[stage]["gates"][name] for r in rows),
                    "gate count",
                )
            for name, (_, mid, _) in s["ci"].items():
                check(
                    isclose(
                        mid,
                        sum(r[stage]["means"][name] for r in rows) / 16,
                        abs_tol=1e-8,
                    ),
                    "panel mean",
                )
    return {
        "rows": out,
        "arms": ARMS,
        "panels": doc["summary"],
        "decoded": doc["decoded"],
        "groups": report.GROUPS,
        "masks": p.MASKS,
    }


def render(doc):
    html = (p.ROOT / "pivot-graft.html.in").read_text()
    check(html.count("__PAYLOAD__") == 1, "single payload")
    data = json.dumps(doc, allow_nan=False, separators=(",", ":"), sort_keys=True)
    return html.replace("__PAYLOAD__", data.replace("<", "\\u003c"))


def run(root=p.ROOT):
    jobs, meta = verify.load(root)
    doc = json.loads((root / "pivot-graft.json").read_bytes())
    check(all(doc[k] == v for k, v in meta.items()), "report sources")
    return render(pack(jobs, doc))


if __name__ == "__main__":
    full.atomic(p.ROOT / "pivot-graft.html", run())
