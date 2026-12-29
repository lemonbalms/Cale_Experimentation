"""Repeat without changing sign, magnitude, mean direction or threshold."""

from experiments.cale import causal_carrier as prior

NAME = "retake-90"
SEED = 280139
weight = prior.weight
project = prior.project
BATCH = prior.BATCH
ARMS = prior.ARMS
RULES = prior.RULES | {"seed": SEED}


def rows():
    return prior.prior.fresh(SEED, "retake")


def contract():
    return prior.prior.screen.design.seal(rows(), RULES)
