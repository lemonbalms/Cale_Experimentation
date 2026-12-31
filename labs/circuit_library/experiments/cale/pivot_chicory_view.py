"""Extract only the paired aggregate readouts for the offline path viewer."""

import json

from experiments.cale import full
from experiments.cale import pivot_chicory as p
from experiments.cale.causal_stats import check


def payload(doc):
    check(len(doc["rows"]) == 48 and doc["spec"] == p.spec(), "design")
    out = []
    for n, row in enumerate(doc["rows"]):
        i, z = divmod(n, 2)
        b, c, w, _ = p.indices(i)
        check(
            (row["row"], row["placement"], row["block"], row["context"])
            == (i, z, b + 1, c)
            and row["code"] == p.CODES[c][z]
            and row["word"] == ("state", "print")[w]
            and row["cue"] == p.CUE[p.position(i)][0],
            "alignment",
        )
        rec = {k: row[k] for k in ("block", "word", "code", "cue", "eligible")}
        rec["head"] = row["alignment"]["22"]
        for read in p.READS:
            data = row[read]["native"]
            rec[read] = {
                "verdict": data["verdict"],
                "interaction": data["interaction"],
                "closer": data["closer"],
                "changes": {
                    k: [
                        data["contrasts"][k]["mean"],
                        data["contrasts"][k]["negative"]["passed"],
                        data["contrasts"][k]["positive"]["passed"],
                        row[read]["events"][a]["wins"],
                        row[read]["events"][b]["wins"],
                    ]
                    for k, (a, b) in p.PAIR.items()
                },
            }
        out.append(rec)
    return {
        "cells": out,
        "verdict": doc["verdict"],
        "overview": {
            r: doc["summary"][0]["counts"][r]["native"]["verdict"] for r in p.READS
        },
    }


def render(root=p.ROOT):
    data = payload(json.loads((root / "pivot-chicory.json").read_bytes()))
    template = (root / "pivot-chicory.html.in").read_text()
    check(template.count("__DATA__") == 1, "template")
    encoded = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    return template.replace("__DATA__", encoded)


if __name__ == "__main__":
    full.atomic(p.ROOT / "pivot-chicory.html", render())
