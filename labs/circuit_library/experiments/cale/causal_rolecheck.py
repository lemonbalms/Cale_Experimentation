"""Repeat all three incompatible alignment tests without choosing a donor."""

from experiments.cale import causal_rolemap as prior

NAME = "rolecheck-77"
SEED = 280122
weight = prior.weight
project = prior.project
BATCH = prior.BATCH
ARMS = prior.ARMS
RULES = prior.RULES | {
    "seed": SEED,
    "replication": "Repeat all frozen comparisons on new lists. No pooling across runs. Count a mechanism supported only if its references and all its tests pass in both runs. Report alignment signatures, strict switch comparisons and full evidence separately, including all failed cells.",
}


def rows():
    return prior.screen.fresh(SEED, "rolecheck", [prior.FORM])


def contract():
    return prior.design.seal(rows(), RULES)
