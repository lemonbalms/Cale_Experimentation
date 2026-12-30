"""Descriptive within-prompt cross-tabulation added after observing the sign rates."""

import json
from collections import Counter

from test_cale_pivot_willow_audit import unpack

from experiments.cale import pivot_willow as p


def trace(rows):
    counts = Counter()
    for v, n, right, truth, alt, correct, _ in rows:
        if not right or not correct:
            continue

        def wins(k, v=v, n=n, truth=truth):
            x = v["cross"]["core"][k][3][n]
            return x[3] == truth and x[5] > x[6]

        a = v["responses"][p.NATIVE]["original"][n][1]
        b = v["responses"]["core"]["original"][n][1]
        if not a > 0 > b:
            continue
        counts["flip"] += 1
        counts["still_correct"] += wins("15")
        counts["drop"] += wins("drop.one")
        counts["up"] += wins("shield.up")
        counts["both"] += wins("shield.both")
        x = v["cross"]["core"]["drop.one"][3][n]
        counts["rescue"] += int(x[3] == alt and x[5] > x[6] and wins("15"))
    return dict(counts)


def joined():
    raw = [
        json.loads((p.ROOT / f"pivot-441/willow-{j}.json").read_bytes())
        for j in range(3)
    ]
    return [
        trace([row for i in range(start, start + 8, 2) for row in unpack(raw, i)])
        for start in (9, 17)
    ]


def test_conditional_readout_does_not_determine_the_winner():
    assert joined() == [
        {
            "flip": 376,
            "still_correct": 329,
            "drop": 245,
            "up": 303,
            "both": 258,
            "rescue": 55,
        },
        {
            "flip": 377,
            "still_correct": 343,
            "drop": 282,
            "up": 325,
            "both": 288,
            "rescue": 50,
        },
    ]
