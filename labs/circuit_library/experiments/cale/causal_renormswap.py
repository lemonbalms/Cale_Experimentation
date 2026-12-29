"""Independent lists under the same fixed conditions."""

from experiments.cale import causal_normswap as p

NAME = "renormswap-134"
SEED = 280198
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
