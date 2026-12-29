"""Independent replication on a separately preflighted cohort."""

from experiments.cale import causal_crosscue as prior

NAME = "cuecheck-93"
SEED = 280142
weight = prior.weight
project = prior.project
BATCH = prior.BATCH
ARMS = prior.ARMS
RULES = prior.RULES | {"seed": SEED, "tokens": prior.fit.HASHES[SEED]}


def rows():
    return prior.fit.fresh(SEED)


def contract():
    return prior.fit.prior.screen.design.seal(rows(), RULES)
