"""Package the path explorer with only the measured tables needed offline."""

import hashlib
import json

from experiments.cale import pivot_larch as p
from experiments.cale.causal_stats import check


def compact(report):
    check(report["count"] == 32256 and len(report["frames"]) == 24, "full report")
    frames = {}
    for name, frame in report["frames"].items():
        for k, arm in frame["arms"].items():
            grid = arm["grid"]
            frames[f"{name}.{k}"] = {
                "eligible": arm["valid"],
                "raw": {
                    edit: {q: grid[edit][q][1] for q in ("C", "wins", "lead")}
                    for edit in ("original", "protected")
                },
                "stats": {key: y[1][0] for key, y in arm["estimates"].items()},
                "passes": arm["verdict"],
                "ids": [arm["routes"][str(q)]["replaced"][1] for q in (1, 2, 3)],
                "live": arm["live"]["protected"]["drift"][1],
                "clamp": arm["clamp"]["protected"]["drift"][1],
            }
    return {
        "frames": frames,
        "cells": report["cells"],
        "decisions": {k: v["routes"] for k, v in report["decisions"].items()},
    }


def render(report, template):
    check(template.count("@@DATA@@") == 1, "single data slot")
    return template.replace(
        "@@DATA@@",
        json.dumps(compact(report), allow_nan=False, separators=(",", ":")).replace(
            "<", r"\u003c"
        ),
    )


def build(root=p.ROOT):
    report = json.loads((root / "pivot-larch.json").read_bytes())
    check(report["spec"] == p.spec(), "plan identity")
    for path, h in report["hashes"].items():
        check(
            hashlib.sha256((root / path).read_bytes()).hexdigest() == h, "source hash"
        )
    return render(report, (root / "pivot-larch.html.in").read_text())


if __name__ == "__main__":
    print(build(), end="")
