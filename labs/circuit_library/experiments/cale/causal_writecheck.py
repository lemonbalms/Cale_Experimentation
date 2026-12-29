"""Independent replication with identical contrasts on unseen lists."""

from experiments.cale import causal_writeparts as source

NAME = "writecheck-113"
SEED = 280169
BATCH = source.BATCH
weight = source.weight
project = source.project
ARMS = source.ARMS
RULES = source.RULES | {"seed": SEED, "tokens": source.source.prior.fit.HASHES[SEED]}


def rows():
    return source.source.prior.fit.fresh(SEED)


def contract():
    return source.source.prior.fit.prior.screen.design.seal(rows(), RULES)
