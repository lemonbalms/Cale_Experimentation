"""Confirm the role of key 15 without changing the native numerical schedule."""

from experiments.cale import causal_axis as axis
from experiments.cale import causal_length as length
from experiments.cale import causal_update as update
from experiments.cale import lab_plan

NAME = "chunk-22"
SEED = 280062
ARMS = update.ARMS
FORMS = length.FORMS
weight = update.weight
RULES = update.RULES | {
    "seed": SEED,
    "design": "Entirely new 48 list pairs. Repeat the design of update-20 including all temporal and head controls. Change both key uses in the native recurrence, or only one at a time.",
    "calculation": "Fix numerical drift observed in update-20 by separating the key times beta term and the unweighted key directly in a single native chunked operator. Preserve original float rounding. Compare with a second untouched native call on the same batch. Require exact native equality except the intended two hybrid rows; exact matching base and changed logits, noop and reconstruction; relative error <1% per batch on receiver outputs for each of all four variants vs the independent FP32 recurrence. The same 0.10 margin threshold and all previous role criteria remain in force.",
}


def rows():
    return length.inputs(SEED, length.SEED, update.SEED, axis.FIT, axis.TEST)


def contract():
    data = rows()
    return RULES | {
        "rows": lab_plan.digest(data),
        "prompts": lab_plan.digest([lab_plan.text(r) for r in data]),
    }
