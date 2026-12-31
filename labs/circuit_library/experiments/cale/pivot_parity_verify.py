"""Verify donor identities and all four sign permutations without a GPU."""

import json
import re

import numpy as np

from experiments.cale import pivot_fjord_verify as engine
from experiments.cale import pivot_parity as p
from experiments.cale.causal_stats import check

INPUTS = "pivot-parity-inputs.json"
TOKENS = (
    "6be02ca11df8f507d852d11128247e55287cbc300301c08a5dfd57bab97c8a0c",
    "8b7d8938100970d9b0f22ae5399d1dc2519a683e0ce02c2d5d971e608c683cfb",
    "c2471976caac971f18aef8d9d87ca54d02655b048cd22069f58f065848fa86cb",
)


def validate(row, i, j):
    check(
        row["checked"] == len(p.NAMES)
        and not row["geometry"]
        and re.fullmatch("[a-f0-9]{64}", row["restored"])
        and all(set(row[k]) == set(p.NAMES) for k in p.READS)
        and row["live"]["native"] == row["fixed"]["native"],
        "arm list",
    )
    check(set(row["signals"]) == set(row["dose"]) == set(p.GROUPS), "heads")
    states = []
    for h in p.GROUPS:
        data = np.asarray(row["signals"][h])
        check(
            data.shape == (64, 2, 26)
            and np.isfinite(data).all()
            and np.abs(data.sum(-1)).max() < 1e-7,
            "signals",
        )
        states.append(data)
        sizes = row["dose"][h]
        check(set(sizes) == set(p.MATCH), "controls")
        for k in p.MATCH:
            x = np.asarray(sizes[k])
            check(
                x.shape == (64, 3)
                and np.isfinite(x).all()
                and (x >= 0).all()
                and np.array_equal(x[:, 0], np.array(sizes["matchQ"])[:, 0]),
                "dose",
            )
    check(
        np.allclose(states[0] + states[1], states[2], atol=1e-10, rtol=0),
        "paired head sum",
    )
    engine.check_scores(row, i, j, p)


def verify_corners(a, b):
    x, y = np.asarray(a), np.asarray(b)
    s = x[:, 0] - y[:, 0]
    expected = (s - s[np.arange(64) ^ 1]) / 4
    check(
        np.allclose(expected, x[:, 1], atol=1e-10, rtol=0)
        and np.allclose(-expected, y[:, 1], atol=1e-10, rtol=0),
        "two-factor signs",
    )


def load(root=p.ROOT):
    jobs, doc = engine.load(
        root, design=p, inputs=INPUTS, tokens=TOKENS, validate_row=validate
    )
    axes = jobs[0][0]["axes"]
    check(
        set(axes) == {"6", "7", "basis6", "basis7", "letters", "projection"}
        and all(re.fullmatch("[a-f0-9]{64}", u) for u in axes.values())
        and doc["projection"] == axes["projection"],
        "readout",
    )
    for j, job in enumerate(jobs):
        source = json.loads((root / f"pivot-682/prefix-{j}.json").read_bytes())
        for i, row in enumerate(job):
            check(
                row["axes"] == axes and row["donor"] == source["rows"][i ^ 2],
                "wording donor",
            )
            for h in p.GROUPS:
                verify_corners(row["signals"][h], job[i ^ 1]["signals"][h])
    doc["axes"] = axes
    return jobs, doc
