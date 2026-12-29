"""Independent replication with identical contrasts on unseen lists."""

from experiments.cale import causal_dosepath as source

NAME = "pathcheck-101"
SEED = 280154
BATCH = source.BATCH
weight = source.weight
project = source.project
ARMS = source.ARMS
RULES = source.RULES | {"seed": SEED, "tokens": source.prior.fit.HASHES[SEED]}


def rows():
    return source.prior.fit.fresh(SEED)


def contract():
    return source.prior.fit.prior.screen.design.seal(rows(), RULES)
