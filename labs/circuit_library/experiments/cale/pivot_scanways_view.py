"""A standalone six-switch reader. Embed group statistics only."""

import json

from experiments.cale import full
from experiments.cale import pivot_scanways as p
from experiments.cale.causal_stats import check


def create(root, d):
    data = []
    for part in d["parts"]:
        for bg in ("n", "f"):
            row = part["backgrounds"][bg]
            base = row["choices"]["base"]
            for gap in ("near", "far"):
                m = row["metrics"][gap]["natural"]
                scores = []
                for i in range(64):
                    k = str(i)
                    q = row["choices"]["paths"][k]
                    r = m["values"][k]
                    scores.append(
                        [
                            r["value"],
                            *r["interval"],
                            q["won"],
                            q["matched"],
                            q["new"],
                            q["ties"],
                            i in m["passed"],
                        ]
                    )
                data.append(
                    {
                        "reference": [base["home"], base["won"], base["reverse"]],
                        "scores": scores,
                        "phi": m["phi"],
                        "eligible": part["eligibility"]["eligible"],
                    }
                )
    check(len(data) == 8 and d["tests"] == 3648, "factorial")
    raw = json.dumps(
        {"data": data, "common": d["common"]["natural"]},
        allow_nan=False,
        separators=(",", ":"),
    )
    template = (root / "pivot-scanways.html.in").read_text()
    check(template.count("@@DATA@@") == 1 and "<" not in raw, "template")
    return template.replace("@@DATA@@", raw)


if __name__ == "__main__":
    d = json.loads((p.ROOT / "pivot-scanways.json").read_bytes())
    check(d["spec"] == p.spec(), "inputs")
    full.atomic(p.ROOT / "pivot-scanways.html", create(p.ROOT, d))
