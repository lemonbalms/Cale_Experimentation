"""Render the discovery allocation and the separate intervention on unseen lists."""

import hashlib
import json

from experiments.cale import pivot_detour as p
from experiments.cale import preflight
from experiments.cale.causal_stats import check


def build(root=p.ROOT):
    source = root / "pivot-bypass.json"
    survey = preflight.read(source)
    test = preflight.read(root / "pivot-detour.json")
    check(
        test["hashes"]["pivot-bypass.json"]
        == hashlib.sha256(source.read_bytes()).hexdigest()
        and survey["selected"] == test["selected"] == p.CHOICE
        and test["spec"] == p.spec()
        and test["cells"].keys() == survey["cells"].keys(),
        "matching discovery and retest",
    )
    cells = {}
    for key, cell in test["cells"].items():
        cells[key] = {
            "survey": {
                pin: values["full"]["lead"]
                for pin, values in survey["cells"][key]["J"].items()
            },
            "outcomes": {
                k: v
                for k, v in cell["endings"]["J"]["outcomes"].items()
                if ".head." in k
            },
            "tests": cell.get("tests"),
            "strict": cell.get("strict"),
        }
    payload = json.dumps(
        {"cells": cells, "verdict": test["verdict"]["site"], "writes": p.prev.WRITES},
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", r"\u003c")
    template = (root / "pivot-bypass.html.in").read_text(encoding="utf-8")
    check(template.count("@@RESULTS@@") == 1, "template")
    return template.replace("@@RESULTS@@", payload)


if __name__ == "__main__":
    print(build(), end="")
