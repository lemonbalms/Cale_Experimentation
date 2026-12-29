"""Independent lists for the frozen suffix path and list-level tests."""

from experiments.cale import causal_flow as prior

NAME = "reflow-85"
SEED = 280133
weight = prior.weight
project = prior.project
ARMS = prior.ARMS
BATCH = prior.BATCH
RULES = prior.RULES | {"seed": SEED}


def rows():
    return prior.fresh(SEED, "reflow")


def contract():
    return prior.screen.design.seal(rows(), RULES)
