"""Offline paired comparisons for the same prompts under two different interventions."""

import json

import numpy as np

from experiments.cale import pivot_split as p
from experiments.cale import pivot_split_report as r
from experiments.cale.causal_stats import check


def collect(root=p.ROOT):
    saved = p.preflight.read(root / "pivot-split.json")
    check(saved["plan"] == p.frozen()["plan"], "wrong study")
    data = {}
    for key in p.GROUPS:
        s = p.Study(key)
        rows, hashes, weights, fit, _ = r.read(root, key)
        check(
            saved[key]["hashes"] == hashes
            and saved["weights"] == weights
            and saved["fit"] == fit,
            "wrong data",
        )
        for j, (tag, pairs) in enumerate(zip(s.GROUPS, s.samples()[1:], strict=True)):
            part = rows[j * 96 : (j + 1) * 96]
            x = r.old.outcome(pairs, part)
            scores = saved[key]["cohorts"][tag]["scores"]
            for i, arm in enumerate((*s.ARMS, "natural")):
                check(
                    np.array_equal(scores[arm]["L"], x["pair"][:, i].mean(0))
                    and np.array_equal(scores[arm]["own"], x["own"][:, i].sum(0))
                    and np.array_equal(scores[arm]["donor"], x["donor"][:, i].sum(0)),
                    "changed summary",
                )
            data[tag] = {
                "arms": [*s.ARMS, "natural"],
                "pairs": pairs,
                "margin": x["pair"].tolist(),
                "own": x["own_gap"].tolist(),
                "donor": x["donor_gap"].tolist(),
                "top": [
                    [
                        ids[0] if a > b else None
                        for ids, (a, b) in zip(
                            row["scores"]["top"], row["scores"]["values"], strict=True
                        )
                    ]
                    for row in part
                ],
            }
    return data


def build(root=p.ROOT):
    template = (root / "pivot-split.html.in").read_text()
    check(template.count("@@DATA@@") == 1, "template token")
    return template.replace(
        "@@DATA@@", json.dumps(collect(root), allow_nan=False, separators=(",", ":"))
    )


if __name__ == "__main__":
    print(build(), end="")
