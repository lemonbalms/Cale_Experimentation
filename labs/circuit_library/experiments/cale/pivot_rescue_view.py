"""Compact offline view. Render only verified synthetic task records."""

import json

from experiments.cale import pivot_rescue as p
from experiments.cale.causal_stats import check


def build(root=p.ROOT):
    evidence = {}
    for key in p.GROUPS:
        obj = p.preflight.read(root / f"pivot-rescue-{key}.json")
        check(obj["plan"] == p.lab_plan.digest(p.PLAN), "stale study")
        evidence[key] = [obj["cohorts"][label] for label in ("A", "B")]
    rows = []
    for paired, challenge in zip(
        evidence["paired"], evidence["challenge"], strict=True
    ):
        items = []
        for c in challenge["cases"]:
            items.append(
                [
                    c["screen"]["word"],
                    c["class"],
                    c["screen"]["top"][0],
                    c["screen"]["lead"],
                    c["arms"],
                ]
            )
        check(len(items) == 96, "challenge cohort")
        rows.append({"mean": paired["means"]["margin"], "items": items})
    template = (root / "pivot-rescue.html.in").read_text()
    payload = json.dumps(rows, separators=(",", ":"), allow_nan=False)
    check(template.count("@@ROWS@@") == 1 and "<" not in payload, "HTML data")
    return template.replace("@@ROWS@@", payload)


if __name__ == "__main__":
    print(build(), end="")
