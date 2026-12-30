"""Offline paired comparisons, using only group summaries."""

import json

from experiments.cale import pivot_anise as p
from experiments.cale.causal_stats import check


def build(d, root=p.ROOT):
    check(
        d["spec"] == json.loads((root / "pivot-anise-inputs.json").read_bytes())
        and len(d["trials"]) == 12
        and d["tails"] == p.TAILS,
        "protocol",
    )
    cells = {}
    for key, t in d["trials"].items():
        _, cue, w = key.split(".")
        values = {}
        for i, label in enumerate(t["labels"]):
            values[label] = [
                t["mean"][i],
                t["interval"][0][i],
                t["interval"][1][i],
                t["verdict"][label],
                d["panels"][cue + "." + w][label],
                d["words"][cue][label],
            ]
        cells[key] = values
    frames = {
        k: {
            name: {
                field: v[field]
                for field in (
                    "gates",
                    "wins",
                    "value",
                    "live",
                    "share",
                    "stressWins",
                    "maxStressLead",
                    "moves",
                    "diagnostics",
                )
            }
            for name, v in frame.items()
        }
        for k, frame in d["frames"].items()
    }
    data = json.dumps(
        {"cells": cells, "frames": frames, "majority": d["majority"]},
        allow_nan=False,
        separators=(",", ":"),
    )
    template = (root / "pivot-anise.html.in").read_text()
    check(template.count("__DATA__") == 1 and "<" not in data, "offline")
    return template.replace("__DATA__", data)


if __name__ == "__main__":
    print(build(json.loads((p.ROOT / "pivot-anise.json").read_bytes())), end="")
