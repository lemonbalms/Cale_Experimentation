"""Disentangle the original ordinal, the printed number and the display slot."""

from experiments.cale import causal_align as prior
from experiments.cale import causal_conduit as design
from experiments.cale import preflight
from experiments.cale.causal_stats import check

NAME = "referent-66"
SEED = 280110
weight = design.weight
project = design.project
BATCH = 8
MODES = ("list", "options", "both")
HYPOTHESES = {
    "ordinal": ["move", "move", "fixed"],
    "number": ["fixed", "move", "move"],
    "slot": ["fixed", "fixed", "fixed"],
}
CONDITIONS = ("fixed", "move", "rot_fixed", "rot_move")
ARMS = (*design.REFERENCE, *(m + "_" + k for m in MODES for k in CONDITIONS))
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "selection": weight.LOCK,
    "arms": list(ARMS),
    "predictions": HYPOTHESES,
    "donor_order": list(MODES),
    "design": "Independent 48 lists. Swap endpoints in source list, swap same two values among response options, fully crossed. Recompute gold and mirror. Both original endings, right-first cue with and without noun prefix. Hold middle values fixed. Transfer post-L23 option deltas induced only by L19 list swap across all three pair types, either fixed or exchanging the two six-token option blocks. For each arm rotate that exact aligned difference by 257 at the same positions and norm-match transfer and control to the recipient's same-layout perturbation within 3% after BF16.",
    "tests": "Same-layout references as align-64 (95%). Each hypothesis predicts fixed or moved endpoint roles for all three donor types. Require positive transfer, higher than alternative alignment and higher than absolute own matched control in all three, both endings and directions. Means of four crossed receivers per list, absolute controls before aggregation. Test contrast signatures separately without strength claims. Two-sided Bonferroni 98.3333% across three hypotheses, 10000 paired list resamples stratified by panel and positive means on both panels. Strict winners and switches descriptive. Retain failures. No separation of physical slot from letter or ordinal from endpoint role.",
}


def variant(r, layout):
    out = prior.variant(r, 1 if layout & 2 else 0)
    nums = list(r["list"])
    if layout & 1:
        nums[0], nums[-1] = nums[-1], nums[0]
    opts = out["options"]
    slot = opts.index(nums[-1])
    q = r["question"].replace(", ".join(r["list"]), ", ".join(nums))
    check(", ".join(nums) in q, "list text mismatch")
    return out | {
        "id": r["id"] + f"_{layout}",
        "layout": layout,
        "list": nums,
        "matched": nums[-1],
        "gold": slot,
        "slot": slot,
        "mirror": opts.index(nums[0]),
        "letter": out["letters"][slot],
        "candidate": [v in nums[2:] for v in opts],
        "question": q,
    }


def rows():
    data = design.fresh(SEED, "referent")
    return [
        variant(r, l)
        for i in range(0, len(data), 2)
        for l in range(4)
        for r in data[i : i + 2]
    ]


def contract():
    return design.seal(rows(), RULES)
