"""Produce an offline view of aggregate factorial contrasts only."""

import json
from math import isclose

from experiments.cale import pivot_mace as p
from experiments.cale.causal_stats import check


def frame(row):
    m = row["means"]
    delta = {"000": [0] * 4}
    for name, (hi, lo) in p.PAIRS.items():
        if hi == "fixed":
            continue
        if lo == "000":
            delta[hi] = m[name]
        else:
            v = [a - b for a, b in zip(m["live"], m[name], strict=True)]
            # These are differences of rounded means from 96 matched rows.
            if lo in delta:
                check(
                    all(
                        isclose(x, y, abs_tol=1e-12, rel_tol=0)
                        for x, y in zip(delta[lo], v, strict=True)
                    ),
                    "path closure",
                )
            else:
                delta[lo] = v
    check(set(delta) == set(p.VERTICES), "cube")
    for k, values in delta.items():
        a = row["matrix"][k]
        check(
            abs(values[-1] * 96 - (a[1][0] + a[2][0] - a[0][1] - a[0][2])) < 1e-10,
            "strict change",
        )
    return {k: row[k] for k in ["wins", "means", "matrix", "ties", "routes"]} | {
        "delta": delta
    }


def build(d, root=p.ROOT):
    check(
        d["spec"] == json.loads((root / "pivot-mace-inputs.json").read_bytes())
        and len(d["trials"]) == 24
        and d["tails"] == p.TAILS,
        "design",
    )
    cells = {}
    for key, t in d["trials"].items():
        cells[key] = {
            name: [t["interval"][0][i], t["interval"][1][i], *t["mean"][i][1:]]
            for i, name in enumerate(t["labels"])
        }
    data = json.dumps(
        {
            "cells": cells,
            "passing": d["passing"],
            "frames": {
                k: {name: frame(v) for name, v in rows.items()}
                for k, rows in d["frames"].items()
            },
        },
        separators=(",", ":"),
        allow_nan=False,
    )
    template = (root / "pivot-mace.html.in").read_text()
    check(template.count("__DATA__") == 1 and "<" not in data, "template")
    return template.replace("__DATA__", data)


if __name__ == "__main__":
    print(build(json.loads((p.ROOT / "pivot-mace.json").read_bytes())), end="")
