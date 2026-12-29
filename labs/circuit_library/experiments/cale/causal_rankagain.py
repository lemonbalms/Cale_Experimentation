"""Independent replication on the next eligible list cohort."""

from experiments.cale import causal_rankpart as source

NAME = "rankagain-95"
SEED = 280145
weight = source.weight
project = source.project
BATCH = source.BATCH
ARMS = source.ARMS
RULES = source.RULES | {"seed": SEED, "tokens": source.prior.fit.HASHES[SEED]}


def rows():
    return source.prior.fit.fresh(SEED)


def contract():
    return source.prior.fit.prior.screen.design.seal(rows(), RULES)
