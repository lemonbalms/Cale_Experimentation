"""Offline paired comparisons, using only group summaries."""

import json

from experiments.cale import pivot_cress as p
from experiments.cale.causal_stats import check


def build(d, root=p.ROOT):
    check(
        d["spec"] == json.loads((root / "pivot-cress-inputs.json").read_bytes())
        and len(d["trials"]) == 24
        and d["tails"] == p.TAILS,
        "protocol",
    )
    cells = {}
    for key, t in d["trials"].items():
        _, cue, w, side = key.split(".")
        values = {}
        for i, label in enumerate(t["labels"]):
            values[label] = [
                t["mean"][i],
                t["interval"][0][i],
                t["interval"][1][i],
                t["verdict"][label],
                d["panels"][cue + "." + w + "." + side][label],
                d["words"][cue][label],
            ]
        cells[key] = values
    frames = {
        k: {
            name: {
                field: v[field]
                for field in (
                    "gates",
                    "means",
                    "interaction",
                    "energy",
                    "wins",
                    "qualified",
                    "paired",
                    "reader",
                    "moves",
                )
            }
            for name, v in frame.items()
        }
        for k, frame in d["frames"].items()
    }
    data = json.dumps(
        {
            "cells": cells,
            "frames": frames,
            "passing": d["passing"],
            "net": d["by_code"],
            "general": d["general"],
        },
        allow_nan=False,
        separators=(",", ":"),
    )
    template = (root / "pivot-cress.html.in").read_text()
    check(template.count("__DATA__") == 1 and "<" not in data, "offline")
    return template.replace("__DATA__", data)


if __name__ == "__main__":
    print(build(json.loads((p.ROOT / "pivot-cress.json").read_bytes())), end="")
