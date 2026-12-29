"""Separate reading an old estimate and orienting an update in one gated delta head."""

from experiments.cale import causal_length as length
from experiments.cale import causal_weight as weight
from experiments.cale import lab_plan, preflight

NAME = "update-20"
SEED = 280059
FORMS = length.FORMS
ARMS = (
    "base",
    "native",
    "original",
    "changed",
    "estimate",
    "direction",
    "first",
    "later",
    "head30",
    "head31",
    "restore",
    "noop",
)
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "selection": weight.LOCK,
    "arms": list(ARMS),
    "design": "Fresh 48 list pairs x languages x left/right wording x lengths 4/5 x two target end ranks. Transfer opposite ordinal within a length and wording from space through layer 21 key 15 at first displayed digit only. Emit gated receiver value heads 30 and 31. No changes to query, value, decay, update strength, or output gate.",
    "calculation": "Independently compute four float32 sequential recurrences on only these heads using the true prefilling inputs. Vary key in the prediction of the previous value and in the outer product update separately at one token. Require relative error <1% on the two receiver outputs per batch for both unedited and fully edited sequential replays vs native chunked attention. Report max error. Require per language mean absolute signed-margin discrepancy for each replay below 0.10 logits; otherwise no mechanism attribution.",
    "control": "First and later emit native changed output only at the first receiver or all later receivers. Head30 and head31 isolate the native change by head. Restore recombines first and later, exact equality. Negative control noop. Never compare a sequential hybrid to an unmatched baseline.",
    "criterion": "Require original >25% correct and native positive mean preference in all forms per language. Primary test whether changing write direction beats changing prior estimate, or conversely. Use Shapley-style symmetric two-order marginal effects and full interaction. Require changed-minus-original and winning marginal positive in each template, language, transfer direction and length/side cell, lower paired 95% bounds >0 pooled for total, winning marginal, and winner minus other. Separately apply same signed criteria to later minus first readout or reverse, and head 30 versus 31. 10000 stratified paired list draws. No assertion of exclusive or general causal role.",
}


def rows():
    return length.inputs(SEED, length.SEED)


def contract():
    data = rows()
    return RULES | {
        "rows": lab_plan.digest(data),
        "prompts": lab_plan.digest([lab_plan.text(r) for r in data]),
    }
