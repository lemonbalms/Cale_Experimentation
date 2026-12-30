"""Reduce the audit to replicable effects and render an offline comparison."""

import json
from collections import defaultdict

from experiments.cale import pivot_teak as p
from experiments.cale.causal_stats import check


def compact(report):
    quality = defaultdict(dict)
    for key, row in report["frames"].items():
        panel, _, _, cue, bg, letter = key.split(".")
        group = f"{letter}.{cue}.{bg}"
        check(letter in panel, "panel")
        for arm, rec in row["comparisons"].items():
            quality[group][arm] = quality[group].get(arm, 0) + int(
                rec["margin"]["valid"]
            )
    check(
        len(quality) == 18 and all(len(v) == 41 for v in quality.values()), "conditions"
    )
    return {
        "quality": dict(quality),
        **{k: report[k] for k in ("intervals", "behavior", "repeated", "selected")},
    }


def build(root=p.ROOT):
    doc = json.loads((root / "pivot-teak.json").read_bytes())
    check(doc["spec"] == p.spec() and doc["count"] == 109728, "measurements")
    template = (root / "pivot-teak.html.in").read_text()
    check(template.count("__DATA__") == 1, "view")
    result = compact(doc)
    details = root / "pivot-teak-precision.json"
    if details.exists():
        precision = json.loads(details.read_bytes())
        check(precision["ids"] == sorted(doc["selected"]["eight"]), "branch identity")
        if "original" in precision:
            result["replay"] = {
                k: [
                    precision[k]["overall"][m]["exact"]
                    for m in ("act", "up", "mid", "output")
                ]
                for k in ("cpu", "cuda", "rows", "front", "columns", "original")
            }
    data = json.dumps(result, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    return template.replace("__DATA__", data)


if __name__ == "__main__":
    print(build(), end="")
