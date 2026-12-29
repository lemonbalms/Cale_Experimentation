"""Repeat the fixed-truth interior permutation on unseen lists."""

from experiments.cale import causal_rivals as prior

NAME = "rivalcheck-87"
SEED = 280136
weight = prior.weight
project = prior.project
BATCH = prior.BATCH
ARMS = prior.ARMS
RULES = prior.RULES | {"seed": SEED}


def rows():
    return prior.fresh(SEED, "rivalcheck")


def contract():
    return prior.prior.screen.design.seal(rows(), RULES)
