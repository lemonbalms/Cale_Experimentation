"""Build a self-contained reader from aggregate writer and outcome contrasts."""

import json

import numpy as np

from experiments.cale import full
from experiments.cale import pivot_senna as p
from experiments.cale.causal_stats import check


def payload(doc):
    values = np.asarray(doc["ratios"])
    check(
        values.shape == (24, 2, 3, 73)
        and np.isfinite(values).all()
        and np.allclose(values[:, :, 2, -1], 1)
        and len(doc["rows"]) == 24,
        "view coverage",
    )
    k = p.WRITES.index(doc["winner"])
    cells = []
    for i in range(24):
        for z in range(2):
            half = p.WRITES[np.argmax(values[i, z, 2] >= 0.5)]
            check(doc["first_half"][i][z] == half, "boundary")
            item = {
                "block": i // 6 + 1,
                "code": p.CODES[i // 2 % 3][z],
                "cue": p.CUE[p.position(i)][0],
                "half": half,
            }
            if i >= 12:
                row = doc["rows"][2 * (i - 12) + z]
                check(
                    row["row"] == i
                    and row["placement"] == z
                    and all(row[q] == item[q] for q in ("block", "code", "cue"))
                    and np.allclose(row["alignment"], values[i, z, :2, k]),
                    "selection",
                )
                item.update(
                    passed=row["passed"],
                    paired=row["paired"],
                    full=row["full"],
                    gaps={
                        name: [c["means"][0], c["passed"]]
                        for name, c in row["contrasts"].items()
                    },
                )
            cells.append(item)
    return {
        "cells": cells,
        "sources": p.WRITES,
        "winner": k,
        "values": values.reshape(48, 3, 73).round(7).tolist(),
    }


def render(root=p.ROOT):
    data = payload(json.loads((root / "pivot-senna.json").read_bytes()))
    template = (root / "pivot-senna.html.in").read_text()
    check(template.count("__DATA__") == 1, "template")
    encoded = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    return template.replace("__DATA__", encoded)


if __name__ == "__main__":
    full.atomic(p.ROOT / "pivot-senna.html", render())
