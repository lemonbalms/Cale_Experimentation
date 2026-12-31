"""Check every natural donor and the two extra logits for absent letters."""

import json
import re

import numpy as np

from experiments.cale import pivot_fjord_verify as engine
from experiments.cale import pivot_graft as p
from experiments.cale import pivot_parity_verify as previous
from experiments.cale.causal_stats import check

INPUTS = "pivot-graft-inputs.json"
TOKENS = (
    "9590b6dbaff2fa509cdf29c0af6646a0ce4c5a44e3e90d7638e9ef8c077b40b4",
    "ff5c7bb8674bdc630f31b234f37607ba19b937799406131afcfc6dac77a2843a",
    "e821377e6f28b927889ced71d566be8a8e01e6e9591a0d826d51430260a97d36",
)


def novel(row, i, j):
    q = p.position(i)
    ids = np.array(
        [
            [ord(w[q]) - 33, ord(w[5 - q]) - 33]
            for pair in p.words(p.donor(i, True))[j::3]
            for w in pair
        ]
    )
    check(
        set(row["novel"]) == set(p.READS)
        and all(set(row["novel"][r]) == set(p.AUX) for r in p.READS),
        "novel arms",
    )
    check(
        row["novel"]["live"]["native"] == row["novel"]["fixed"]["native"],
        "novel native",
    )
    x = np.array([row["novel"][r][k] for r in p.READS for k in p.AUX])
    y = np.array([row[r][k] for r in p.READS for k in p.AUX])
    check(x.shape == (len(p.AUX) * 2, 64, 2) and np.isfinite(x).all(), "extra scores")
    for pos in range(2):
        first = y[:, :, 2] == ids[:, pos]
        listed = first | (y[:, :, 3] == ids[:, pos])
        bound = np.where(first, y[:, :, 4], y[:, :, 5])
        check(
            (x[:, :, pos] <= bound).all()
            and (x[:, :, pos][listed] == bound[listed]).all(),
            "novel rank",
        )


def validate(row, i, j):
    names = p.row_names(i)
    check(
        row["checked"] == len(names)
        and not row["geometry"]
        and re.fullmatch("[0-9a-f]{64}", row["restored"])
        and all(set(row[k]) == set(names) for k in p.READS)
        and row["live"]["native"] == row["fixed"]["native"],
        "row arms",
    )
    engine.check_scores(row, i, j, p)
    s = np.asarray(row["signals"])
    check(
        s.shape == (64, 2, 26)
        and np.isfinite(s).all()
        and np.max(abs(s.sum(-1))) < 1e-7,
        "direct letter scores",
    )
    ds = row["dose"]
    if i < p.HOLDOUT:
        check(set(ds) == set(p.MATCH), "displacement labels")
        for name, stats in ds.items():
            a = np.array(stats)
            ref = "homeQ" if name.startswith("home") else "size_same" + name[-1]
            check(
                a.shape == (64, 3)
                and np.isfinite(a).all()
                and (a >= 0).all()
                and np.array_equal(a[:, 0], np.array(ds[ref])[:, 0]),
                "displacements",
            )
        novel(row, i, j)
    else:
        check(not ds and not row["donor"] and "novel" not in row, "donors are unedited")


def load(root=p.ROOT):
    jobs, doc = engine.load(
        root, design=p, inputs=INPUTS, tokens=TOKENS, validate_row=validate
    )
    axes = jobs[0][0]["axes"]
    edited = jobs[0][0]["edited"]
    check(
        set(axes) == {"6", "7", "basis6", "basis7", "letters", "projection"}
        and all(re.fullmatch("[0-9a-f]{64}", key) for key in [*axes.values(), edited])
        and axes["projection"] == doc["projection"] != edited,
        "projection fingerprints",
    )
    for j, job in enumerate(jobs):
        seals = json.loads((root / f"pivot-688/prefix-{j}.json").read_bytes())["rows"]
        for i, row in enumerate(job):
            check(row["axes"] == axes and row["edited"] == edited, "constant axes")
            previous.verify_corners(row["signals"], job[i ^ 1]["signals"])
            if i < p.HOLDOUT:
                n = p.donor(i)
                k = p.donor(i, True)
                check(
                    row["donor"]
                    == {
                        "same": [seals[n], seals[n ^ 1]],
                        "cross": [seals[n ^ 2], seals[n ^ 3]],
                        "novel": [seals[k], seals[k ^ 1]],
                    },
                    "donor fingerprints",
                )
    doc.update(axes=axes, edited=edited)
    return jobs, doc
