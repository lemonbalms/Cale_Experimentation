"""Test two L19 inputs on the same lists, then account for their joint response."""

from experiments.cale import causal_conduit as design
from experiments.cale import causal_routes as prior
from experiments.cale import preflight

NAME = "combined-69"
SEED = 280114
weight = prior.weight
project = prior.project
START = 2
SINGLE = ("list19", "choices19")
ARMS = (*prior.ARMS, *(op + "_" + k for k in SINGLE for op in ("put", "noise", "sham")))
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "heads": weight.LOCK,
    "arms": list(ARMS),
    "reference": prior.prior.REFERENCE.replace(
        "L19 source line", "joint L19 list and choice lines"
    ),
    "design": "L19 list and choices together, 43 tokens. Split resulting L23 changes exactly as routes-68 on a fresh sample. Early denotes the list. Additionally at L19 test list-only and choices-only, with a 257-coordinate rotation both on placement and on removal on the joint background. No edits on the question or response instruction at L19.",
    "start_offset_index": START,
    **prior.TESTS,
    "inputs": "Compare L19 singletons in both transfer directions and endings. Same criteria as L23, Bonferroni over two. Require joint minus each single positive in both panels and at paired 97.5% lower bound for signed logit advantage. Separately for each ending require more strict simultaneous switches than each singleton at same threshold and than joint rotation per switch rule. Report signed joint-minus-sum separately. Test on all lists, no selection by baseline, no claims about necessity outside these swaps.",
}


def rows():
    return design.fresh(SEED, "combined")


def contract():
    return design.seal(rows(), RULES)
