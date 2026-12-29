"""Repeat the response-position test with only the space-to-K15 path open."""

from experiments.cale import causal_factor as factor
from experiments.cale import causal_letter as letter
from experiments.cale import causal_relay as relay
from experiments.cale import lab_plan
from experiments.cale.causal_stats import check

NAME = "cascade-34"
SEED = 280074
weight = factor.weight
FORMS = relay.FORMS
GROUPS = relay.GROUPS
ARMS = relay.ARMS
RULES = relay.RULES | {
    "seed": SEED,
    "transfer": "48 additional lists disjoint from factor, letter, relay. Repeat the relay layout. Swap only layer 21 input at the space immediately before the first option number with its opposite-rank counterpart; permit only K15 at the next position to change at scan input. Keep just the changed pre-projection outputs of heads 30/31 at the final digits of the two candidates. Compare the same norm at noncandidate final digits (post-cast relative error <3%).",
    "replication": "Apply the same fixed five bands, contrasts, controls and stratified bootstrap seeds as relay-33. Require both independent studies to pass for a shared band. Do not add up fractions, assume identical scales, or infer that this is the exclusive or spontaneously used route.",
}


def rows():
    return factor.generate(SEED, False, factor.SEED, letter.SEED, relay.SEED)


def contract():
    data = rows()
    check(all(factor.render(r) == lab_plan.text(r) for r in data), "noncanonical order")
    return RULES | {"rows": factor.place.prior.natural.digest(data)}
