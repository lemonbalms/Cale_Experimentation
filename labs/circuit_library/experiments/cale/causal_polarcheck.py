"""Separate replication of the crossed sign and question-state experiment."""

from experiments.cale import causal_polarity as source

NAME = "polarcheck-97"
SEED = 280147
BATCH = source.BATCH
weight = source.weight
project = source.project
ARMS = source.ARMS
RULES = source.RULES | {"seed": SEED, "tokens": source.prior.fit.HASHES[SEED]}


def rows():
    return source.prior.fit.fresh(SEED)


def contract():
    return source.prior.fit.prior.screen.design.seal(rows(), RULES)
