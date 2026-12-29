"""Factor the propagated choice row into endpoint difference, mean and remainder."""

from experiments.cale import causal_conduit as design
from experiments.cale import preflight

NAME = "contrast-67"
SEED = 280112
weight = design.weight
project = design.project
PARTS = ("opposite", "common", "other")
OPS = ("put", "hold", "noise", "sham", "replay")


def arms(parts):
    return (*design.REFERENCE, *(op + "_" + k for k in parts for op in OPS))


ARMS = arms(PARTS)
REFERENCE = "Same 48-list layout as conduit-57 on new lists. Require gain in strict accuracy and signed last vs first gap upon omission, transfer from the L19 source line, relay of just its induced L23 choice line on clean, both above absolute norm-matched rotations, and loss on blocking relay in send. Both endings, both directions. Positive means in both 24-list panels and lower paired 95% bound, 10000 within-panel draws."
TEST = "Add one part on clean and subtract it on full relay before rounding to BF16. Compare both signed transfer and removal loss with absolute effects of rotating the respective realized change by 257 hidden coordinates, matching the 24-token change norm per input to within 3%. Require all four measures positive in both panels and interval lower bound in all four cells. Bonferroni over parts. Reinsert retained full precision parts before BF16 rounding, require exact relay state and logits. Also require send restoration and identical noop. Report strict simultaneous switches on each same list across directions, ties fail."
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "heads": weight.LOCK,
    "arms": list(ARMS),
    "reference": REFERENCE,
    "design": "Within receiver and layout reshape the L23 relay change as 4 options x 6 tokens. On the blocks corresponding to first and last original list entries put their position-wise mean on both (common), half last-minus-first on last and its negative on first (opposite). Other two blocks form other. Verify exact recomposition at BF16. No change outside the choice row.",
    "primary": TEST,
    "secondary": "All 8 coalitions. For each part report its mean signed marginal across all 6 orders and require per-row additivity. Claim majority only if primary passes and this mean marginal minus half relay clears the same test across all cells. Compare simultaneous strict switches to put rotation with same test separately. No inference of stored weights, necessity outside this relay, or role vs correctness.",
}


def rows():
    return design.fresh(SEED, "contrast")


def contract():
    return design.seal(rows(), RULES)
