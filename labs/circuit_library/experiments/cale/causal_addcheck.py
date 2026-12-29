"""Unchanged natural-pair cross on independent lists."""

from experiments.cale import causal_beforeadd as p

NAME = "addcheck-116"
SEED = 280176
ARMS = p.ARMS
EDITS = p.EDITS
BATCH = p.BATCH
SITES = p.SITES
FINGERPRINTS = p.FINGERPRINTS
RULES = p.RULES | {"seed": SEED}
contract_for = p.contract_for


def rows():
    return p.old.prompts.make(SEED, p.FRAMES)


def contract():
    return contract_for(rows(), RULES)
