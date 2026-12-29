"""Independent lists under the same fixed conditions."""

from experiments.cale import causal_bearing as p

NAME = "bearcheck-124"
SEED = 280184
FRAMES = p.FRAMES
BATCH = p.BATCH
EDITS = p.EDITS
ARMS = p.ARMS
SITES = p.SITES
FINGERPRINTS = p.FINGERPRINTS
RULES = p.RULES | {"seed": SEED}
contract_for = p.contract_for


def rows():
    return p.prompts.make(SEED, FRAMES)


def contract():
    return contract_for(rows(), RULES)
