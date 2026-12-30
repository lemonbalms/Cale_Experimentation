"""Generate the offline comparison from the two validated summaries."""

import json

from experiments.cale import pivot_atlas as p
from experiments.cale import preflight
from experiments.cale.causal_stats import check


def build(root=p.ROOT):
    tally = preflight.read(root / "pivot-tally.json")
    atlas = preflight.read(root / "pivot-atlas.json")
    specific = preflight.read(root / "pivot-atlas-specificity.json")
    check(
        atlas["hashes"] == specific["hashes"] and len(specific["pairs"]) == 24,
        "rival evidence",
    )
    check(len(tally["cases"]) == 62 and atlas["spec"] == p.spec(), "missing records")
    groups = [v for g in atlas["cohorts"].values() for v in g.values()]
    check(len(groups) == 4 and all(len(g["cases"]) == 384 for g in groups), "cohorts")
    payload = {
        "tally": [[r["word"], r["outcome"]] for r in tally["cases"]],
        "total": tally["total"],
        "groups": groups,
        "code": atlas["code"],
        "claims": atlas["replicated"],
        "labels": p.LETTERS,
        "arms": p.ARMS,
        "pairs": specific["pairs"],
    }
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    template = (root / "pivot-atlas.html.in").read_text()
    check(template.count("@@DATA@@") == 1 and "<" not in data, "payload")
    return template.replace("@@DATA@@", data)


if __name__ == "__main__":
    print(build(), end="")
