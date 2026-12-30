"""Static interactive reader for the position and fixed-weight comparisons."""

import hashlib
import json

from experiments.cale import pivot_lyra as p
from experiments.cale.causal_stats import check


def build(root=p.ROOT):
    src = json.loads((root / "pivot-lyra.json").read_bytes())
    check(src["spec"] == p.spec() and src["count"] == 8112, "report")
    for name, h in src["hashes"].items():
        check(hashlib.sha256((root / name).read_bytes()).hexdigest() == h, "source")
    values = {}
    for tag, cell in src["cells"].items():
        frame, ch = tag.rsplit(".", 1)
        value = {}
        for path, arm in (("live", "core"), ("held", "core.7")):
            f = src["frames"][frame]
            win = f["scores"][p.NATIVE][ch]["C"]
            n = f["scores"][arm][ch]["T"]
            value[path] = {
                "win": win,
                "T": n,
                "C": f["scores"][arm][ch]["C"],
                "moved": cell["verdict"][arm],
                "reader": {
                    k: [
                        v["kept"],
                        v["stable"],
                        v["outcomes"][0][path]["T"],
                        v["paths"][path]["restored"],
                        v["paths"][path]["protected"],
                        v["paths"][path]["strong"],
                        v["mean_abs_drift"],
                        v["outcomes"][1][path]["T"],
                        v["outcomes"][2][path]["T"],
                        src["doses"][k]["usable"],
                    ]
                    for k, v in cell["reader"].items()
                },
            }
        values[tag] = value
    out = {
        "cells": values,
        "tests": {k: v["paths"] for k, v in src["comparisons"].items()},
    }
    template = (root / "pivot-lyra.html.in").read_text()
    check(
        len(values) == 32
        and len(out["tests"]) == 16
        and template.count("@@DATA@@") == 1,
        "coverage",
    )
    return template.replace(
        "@@DATA@@",
        json.dumps(out, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c"),
    )


if __name__ == "__main__":
    print(build(), end="")
