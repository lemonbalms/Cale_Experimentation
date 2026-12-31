"""Bind the positional experiment to its source, paired endpoints and gate checks."""

import numpy as np

from experiments.cale import pivot_fjord_verify as shared
from experiments.cale import pivot_strait as p
from experiments.cale.causal_stats import check

TOKENS = (
    "e81384db65eca144d501ea1b061fe3bfd7b6d7f82080d9dd07383f11a0f6d9f2",
    "4db28f7ac8211b4a4565fe9bd7fd73a431b83aa82cd2408206609848450a60de",
    "ed13936412c4ed5a6c4c64b5d49d0f4835dfbe99d1dbd9b23c2aa62e3075f335",
)
INPUTS = "pivot-strait-inputs.json"


def validate_local(row, design=p):
    p = design
    check(
        set(row["local"]) == {"6", "7"} and row["verified"] == len(p.CORNERS),
        "head coverage",
    )
    for data in row["local"].values():
        x = np.asarray(data)
        check(
            x.shape == (2, len(p.CORNERS), 64) and np.isfinite(x).all(), "local stages"
        )
        for n, (q, g, k, v) in enumerate(p.CORNERS):
            if g:
                check(
                    np.array_equal(x[0, n], x[0, p.CORNERS.index((q, 0, k, v))]),
                    "gate leakage",
                )


def validate(row, i, j, design=p):
    p = design
    check(
        row["checked"] == len(p.NAMES)
        and not row["geometry"]
        and all(set(row[r]) == set(p.NAMES) for r in p.READS)
        and row["live"]["native"] == row["fixed"]["native"]
        and isinstance(row["restored"], str)
        and len(row["restored"]) == 64
        and all(k in "0123456789abcdef" for k in row["restored"]),
        "arms",
    )
    validate_local(row, p)
    shared.check_scores(row, i, j, p)


def load(root=p.ROOT):
    return shared.load(
        root, design=p, inputs=INPUTS, tokens=TOKENS, validate_row=validate
    )
