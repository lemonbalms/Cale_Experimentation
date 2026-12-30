"""Build the offline paired-effects explorer. Only aggregate data enter the document."""

import json

from experiments.cale import pivot_clove as p
from experiments.cale.causal_stats import check


def build(d, root=p.ROOT):
    check(
        d["spec"] == json.loads((root / "pivot-clove-inputs.json").read_bytes())
        and d["tails"] == p.TAILS
        and len(d["frames"]) == 16,
        "study",
    )
    view = {}
    for key, row in d["frames"].items():
        group, cue, word = key.split(".")
        pair = group[:2] + "." + cue
        trial = d["trials"][key]
        table = {}
        for i, label in enumerate(trial["labels"]):
            if label.endswith("strict") and not label.endswith("live.strict"):
                continue
            table[label] = [
                trial["mean"][i],
                *[v[i] for v in trial["interval"]],
                trial["verdict"][label],
                d["panels"][pair + "." + word][label],
                d["words"][pair][label],
            ]
        view[key] = {
            "cells": {
                k: [
                    v[group[0] + ".live"],
                    v[group[1] + ".live"],
                    row["paired"][k]["live"],
                    row["signal"][k],
                ]
                for k, v in row["results"].items()
                if "." not in k
            },
            "effects": table,
            "baseline": row["baseline"]["eligible"],
            "gates": row["gates"],
        }
    body = (root / "pivot-clove.html.in").read_text()
    check(body.count("__DATA__") == 1, "one payload")
    return body.replace(
        "__DATA__",
        json.dumps(
            view, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).replace("<", "\\u003c"),
    )


if __name__ == "__main__":
    print(build(json.loads((p.ROOT / "pivot-clove.json").read_bytes())), end="")
