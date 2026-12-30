"""Build the standalone path viewer only from the frozen report and its checked inputs."""

import hashlib
import json

from experiments.cale import pivot_elm as p
from experiments.cale.causal_stats import check


def build(root=p.ROOT):
    report = json.loads((root / "pivot-elm.json").read_bytes())
    check(report["spec"] == p.spec() and report["count"] == 6648, "study")
    for name, digest in {
        **report["hashes"],
        "pivot-cedar.json": p.old.CALIBRATION,
    }.items():
        check(
            hashlib.sha256((root / name).read_bytes()).hexdigest() == digest,
            "original scores",
        )

    def strip(obj):
        if isinstance(obj, list):
            return [strip(x) for x in obj]
        if isinstance(obj, dict):
            return {
                k: strip(x)
                for k, x in obj.items()
                if k not in ("tests", "geometry", "means", "turns", "controls", "route")
            }
        return obj

    template = (root / "pivot-elm.html.in").read_text()
    check(template.count("@@DATA@@") == 1, "template")
    return template.replace(
        "@@DATA@@",
        json.dumps(
            strip(report["frames"]), separators=(",", ":"), allow_nan=False
        ).replace("<", r"\u003c"),
    )


if __name__ == "__main__":
    print(build(), end="")
