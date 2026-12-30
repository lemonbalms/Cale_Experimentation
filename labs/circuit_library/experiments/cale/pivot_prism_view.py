"""Render the 32-head screen and its independent confirmation in one offline page."""

import hashlib
import json

from experiments.cale import pivot_splithead as p
from experiments.cale import preflight
from experiments.cale.causal_stats import check


def build(root=p.ROOT):
    ref = root / "pivot-prism.json"
    discovery = preflight.read(ref)
    fresh = preflight.read(root / "pivot-splithead.json")
    check(
        fresh["spec"] == p.spec()
        and discovery["spec"] == p.prev.spec()
        and fresh["hashes"]["pivot-prism.json"]
        == hashlib.sha256(ref.read_bytes()).hexdigest()
        and discovery["selected"] == fresh["choice"] == p.CHOICE,
        "verified inputs",
    )
    survey = {
        k: [v["J"][f"h{h}"]["ratio"] for h in p.prev.HEADS]
        for k, v in discovery["cells"].items()
    }
    cells = {}
    for key, v in fresh["cells"].items():
        j = v["endings"]["J"]
        cells[key] = {
            "ratio": j["ratio"],
            "outcomes": {
                k: q
                for k, q in j["outcomes"].items()
                if k in p.ARMS
                or k.partition(":")[2]
                in {
                    m + "." + t
                    for m in ("insert", "repair")
                    for t in ("gate", "up", "both")
                }
            },
            "eligible": v["eligible"],
            "decisions": v.get("decisions", {}),
        }
    data = json.dumps(
        {
            "survey": survey,
            "cells": cells,
            "choice": p.CHOICE,
            "verdict": fresh["verdict"],
        },
        separators=(",", ":"),
        allow_nan=False,
    )
    return (
        (root / "pivot-prism.html.in")
        .read_text()
        .replace("@@DATA@@", data.replace("<", r"\u003c"))
    )


if __name__ == "__main__":
    print(build(), end="")
