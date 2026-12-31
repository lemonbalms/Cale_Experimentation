"""Reject mismatched held-out prompts, missing pair edits or incomplete reversals."""

from experiments.cale import pivot_littoral_verify as last
from experiments.cale import pivot_newline as p
from experiments.cale.causal_stats import check

TOKENS = (
    "194dfa30e85387befedb2ab33e7c009fb6ac2dda97504ec4ae18e5ae0d0d803f",
    "00e0a7e790ca3290e903f8118a0a1c867c9a6316ae64013b8a052eede09ee3ac",
    "83577b814ca73b95e8d59ee8b089bbab0b9fc2f49fd325377d29eeb3317adb58",
)
INPUTS = "pivot-newline-inputs.json"


def validate(row, i, j):
    last.prior.validate(row, i, j, p)
    last.changes(row["changed"])
    check(
        row["groupChecks"] == 12
        and row["identicalSplices"] == 8
        and row["pairSplices"] == 24,
        "joint identity",
    )


def load(root=p.ROOT):
    jobs, meta = last.prior.shared.load(
        root, design=p, inputs=INPUTS, tokens=TOKENS, validate_row=validate
    )
    for job in jobs:
        for i in range(0, p.CELLS, 2):
            check(job[i]["changed"] == job[i + 1]["changed"], "same pairs")
    return jobs, meta
