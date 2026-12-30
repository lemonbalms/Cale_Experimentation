"""Offline comparison of accuracy, score stability and interference."""

import hashlib
import json

from experiments.cale import pivot_flint as p
from experiments.cale.causal_stats import check


def build(root=p.ROOT):
    report = json.loads((root / "pivot-flint.json").read_bytes())
    check(
        report["spec"] == p.spec()
        and report["count"] == 7272
        and len(report["cells"]) == 24,
        "report",
    )
    for file, expected in {
        **report["hashes"],
        "pivot-cedar.json": p.CALIBRATION,
    }.items():
        check(
            hashlib.sha256((root / file).read_bytes()).hexdigest() == expected,
            "raw data",
        )
    data = {}
    for tag, cell in report["cells"].items():
        fr, ch = tag.rsplit(".", 1)
        j = fr[:2].index(ch)
        score = report["frames"][fr]["last"]["scores"]
        clean = score[p.NATIVE][j]["C"]
        row = {
            "clean": clean,
            "first": report["frames"][fr]["first"]["scores"][p.NATIVE][j]["C"],
            "route": cell["route"]["passed"],
            "undo": score["rest"][j]["C"],
            "edit": {},
        }
        for m, info in cell["edits"].items():
            v = info["interference"]
            q = {
                "valid": report["doses"][m]["valid"],
                "drift": info["own"]["drift"],
                "stable": info["own"]["stable"],
                "changes": v["changes"],
                "exact": v["exact"],
            }
            for scope in p.SCOPES:
                e = info[scope]
                q[scope] = {
                    "kept": e["kept"],
                    "first": e["first_kept"],
                    "paths": e["paths"],
                }
            row["edit"][m] = q
        data[tag] = row
    template = (root / "pivot-flint.html.in").read_text()
    check(template.count("@@DATA@@") == 1, "viewer")
    return template.replace(
        "@@DATA@@",
        json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
            "<", r"\u003c"
        ),
    )


if __name__ == "__main__":
    print(build(), end="")
