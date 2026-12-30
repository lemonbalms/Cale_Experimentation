"""Offline, source-bound view of channel loss, reverse insertion, and weight edits."""

import hashlib
import json

from experiments.cale import pivot_hazel as p
from experiments.cale.causal_stats import check


def build(root=p.ROOT):
    report = json.loads((root / "pivot-hazel.json").read_bytes())
    check(
        report["spec"] == p.spec()
        and report["count"] == 6912
        and len(report["frames"]) == 12,
        "report",
    )
    for name, digest in report["hashes"].items():
        check(
            hashlib.sha256((root / name).read_bytes()).hexdigest() == digest,
            "source hash",
        )
    frames = {}
    for name, frame in report["frames"].items():
        row = {"base": sum(y for _, y in frame["last"]["baseline"]["wins"])}
        for level, results in frame["results"].items():
            row[level] = {}
            for path, item in results.items():
                cells = {}
                for op in ("drop", "keep", "zero"):
                    for n in p.SIZES:
                        tag = op + str(n)
                        c = item["channels"][tag]
                        cells[tag] = [
                            c["delta"][1],
                            c["controls"]["matched"][1],
                            c["controls"]["first"][1],
                            c["selective"],
                            c["transitions"]["restored"][1],
                        ]
                scores = item["choices"]["last"]
                v = item["vector"]["effects"]
                row[level][path] = {
                    "effects": cells,
                    "vector": [v[k][1] for k in ("value", "gate", "both")],
                    "counts": {k: [v["C"][1], v["T"][1]] for k, v in scores.items()},
                }
        frames[name] = row
    data = {"sets": report["sets"], "frames": frames}
    template = (root / "pivot-hazel.html.in").read_text()
    check(template.count("@@DATA@@") == 1, "template")
    return template.replace(
        "@@DATA@@",
        json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
            "<", r"\u003c"
        ),
    )


if __name__ == "__main__":
    print(build(), end="")
