"""Render a compact, offline comparison of all 16 MLP38 interventions."""

import hashlib
import json

from experiments.cale import pivot_grove as p
from experiments.cale.causal_stats import check


def build(root=p.ROOT):
    report = json.loads((root / "pivot-grove.json").read_bytes())
    check(
        report["spec"] == p.spec()
        and report["count"] == 9024
        and len(report["frames"]) == 12,
        "analysis",
    )
    for name, digest in report["hashes"].items():
        check(
            hashlib.sha256((root / name).read_bytes()).hexdigest() == digest,
            "source hash",
        )
    frames = {}
    for name, record in report["frames"].items():
        v = {"native": record["last"]["baseline"]["wins"]}
        for level, levels in record["results"].items():
            v[level] = {}
            for path, row in levels.items():
                blocks = {}
                for k, x in row["blocks"].items():
                    blocks[k] = {
                        "increase": x["drop"]["gap"],
                        "recover": x["drop"]["transitions"]["restored"],
                        "criteria": x["criteria"],
                        "first": x["controls"]["first"],
                        "valid": x["valid"],
                    }
                v[level][path] = {
                    "masks": [row["choices"][i] for i in p.CORNERS],
                    "blocks": blocks,
                    "order": {k: x["mean"] for k, x in row["order"].items()},
                }
        frames[name] = v
    template = (root / "pivot-grove.html.in").read_text()
    check(template.count("@@DATA@@") == 1, "template")
    return template.replace(
        "@@DATA@@",
        json.dumps(frames, separators=(",", ":"), allow_nan=False).replace(
            "<", r"\u003c"
        ),
    )


if __name__ == "__main__":
    print(build(), end="")
