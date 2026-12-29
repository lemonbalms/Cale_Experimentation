"""Discovery only. Extract a signed choice direction from unseen list pairs."""

from experiments.cale import causal_roles as prior
from experiments.cale import lab_plan, preflight

NAME = "basis-36"
SEED = 280077
weight = prior.weight
factor = prior.factor
FORMS = prior.FORMS
HISTORY = (
    factor.SEED,
    prior.letter.SEED,
    prior.relay.SEED,
    prior.cascade.SEED,
    prior.SEED,
)
WIDTHS = (1, 4, 16)
RULES = {
    "seed": SEED,
    "selection": weight.LOCK,
    "model": preflight.REVISION,
    "design": "48 discovery lists, four slot and printed-letter layouts and two right ranks per language. Collect four physical option-final 256-vectors before layer 21 output projection, heads 30 and 31. No response scores, item exclusion or model updates.",
    "fit": "For each language separately and each candidate slot in each matched pair take selected minus unselected at the same token, using discovery labels only. Normalize the average difference into axis one. Complete with leading 15 right singular vectors after removing this direction. Canonicalize each sign by largest absolute loading. Save full precision. Rank 1,4,16 fixed in advance.",
    "holdout": "Use the opposite language basis. The one-dimensional result is primary. Do not select the better language or dimension on held-out cases. Selection of the correct slot must not enter the intervention or choose orientation at test time.",
}


def fresh(seed, *extra):
    return factor.generate(seed, True, *HISTORY, *extra)


def rows():
    return fresh(SEED)


def contract():
    data = rows()
    return RULES | {"rows": lab_plan.digest([data, [factor.render(r) for r in data]])}
