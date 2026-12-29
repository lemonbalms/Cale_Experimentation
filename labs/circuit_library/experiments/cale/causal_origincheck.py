"""Independent replication with identical contrasts on unseen lists."""

from experiments.cale import causal_originscan as source

NAME = "origincheck-105"
SEED = 280158
BATCH = source.BATCH
weight = source.weight
project = source.project
ARMS = source.ARMS
RULES = source.RULES | {
    "locked": "3e5d4d6443d3b8bca9cd7ec6fd68a00126f2e52e3a00375e4b6c73184d88788a",
    "seed": SEED,
    "tokens": source.prior.fit.HASHES[SEED],
}


def rows():
    return source.prior.fit.fresh(SEED)


def contract():
    return source.prior.fit.prior.screen.design.seal(rows(), RULES)
