"""Verify paired changes, shared KV isolation and complete nested replay results."""

from experiments.cale import pivot_littoral as p
from experiments.cale import pivot_strait_verify as prior
from experiments.cale.causal_stats import check

TOKENS = (
    "ee9fab0b06bca0b7bba52b8371b742205ae20e8fc48264d1b86a23e899e0b74a",
    "5125cc13ce068dea07b7734cae9f81720d589565d4459ed0157a6ccc88f5d037",
    "fc377e1fab2e4d3ce85b03c65f1da07b20ea4b29ecab98273beb84beef815cf1",
)
INPUTS = "pivot-littoral-inputs.json"


def changes(d):
    check(set(d) == {"x", "k", "v"}, "sources")
    for key, pair in d.items():
        check(len(pair) == 2, "placements")
        for z, row in enumerate(pair):
            check(
                len(row) == 64
                and all(type(n) is int and 0 <= n <= 32 for n in row)
                and not any(row[:23]),
                "prefix identity",
            )
            if key != "x":
                check(
                    all(n <= m for n, m in zip(row, d["x"][z], strict=True)),
                    "projected count",
                )


def validate(row, i, j):
    prior.validate(row, i, j, p)
    changes(row["changed"])
    check(row["groupChecks"] == 12 and row["identicalSplices"] == 8, "shared group")


def load(root=p.ROOT):
    jobs, meta = prior.shared.load(
        root, design=p, inputs=INPUTS, tokens=TOKENS, validate_row=validate
    )
    for job in jobs:
        for i in range(0, p.CELLS, 2):
            check(job[i]["changed"] == job[i + 1]["changed"], "same pairs")
    return jobs, meta
