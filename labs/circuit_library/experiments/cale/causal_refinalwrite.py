"""Untouched independent lists for the answer projection study."""

from experiments.cale import causal_finalwrite as p

NAME = "refinalwrite-138"
SEED = p.SEEDS[1]
FRAMES = p.FRAMES
BATCH = p.BATCH
EDITS = p.EDITS
ARMS = p.ARMS
SITES = p.SITES
FINGERPRINTS = p.FINGERPRINTS
RULES = p.RULES | {"seed": SEED}
contract_for = p.contract_for


def rows():
    return p.prior.generate(SEED)


def contract():
    return contract_for(rows(), RULES)
