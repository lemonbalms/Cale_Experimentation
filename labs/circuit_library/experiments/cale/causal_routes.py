"""Partition all valid L23 positions downstream of the L19 source-line transplant."""

from experiments.cale import causal_contrast as prior
from experiments.cale import preflight

NAME = "routes-68"
SEED = 280113
weight = prior.weight
project = prior.project
PARTS = ("early", "choices", "tail")
START = 2
PAIRS = tuple("pair_" + k for k in PARTS)
ARMS = (*prior.arms(PARTS), *(op + "_" + k for k in PAIRS for op in ("noise", "sham")))
TESTS = {
    "primary": "Separate the change induced by L19 swap at L23 into three disjoint spans of valid positions. Place singleton on clean or clamp it to clean in send. Pairs are named after the omitted span. All 8 coalitions, verify recovery of all valid positions and A-D scores for every reassembly. Noop, duplicate choice arm and complement must agree. Rotate the change of each singleton and pair by 257 coordinates within each token and match its norm across all affected positions on addition and on withdrawal within 3% after BF16. Require signed transfer, send minus clamped, and both minus absolute corresponding control shifts positive in both 24-list panels and paired interval lower bounds in all 4 cells. 10000 paired draws, Bonferroni over six subsets.",
    "marginal": "For three singleton spans calculate mean marginal over all six insertion orders on the signed logit shift; check exact additivity. Majority only for a primary passing span with marginal over half the total under the same six-way correction in all four cells. Report complement effect and separately require paired gain over each constituent for a joint advantage claim on a passing pair. Show interaction on clean without assuming additivity.",
    "switch": "Same-list strict simultaneous first-to-last in original and last-to-first in omission among eligible lists starting with those opposite winners. Require frequency above its transfer rotation in each ending with same two-panel rule and seven-way Bonferroni for six subsets and unpartitioned send. Report strict counts of all arms. No claim of storage or other task transfer.",
}
RULES = {
    "model": preflight.REVISION,
    "seed": SEED,
    "heads": weight.LOCK,
    "arms": list(ARMS),
    "reference": prior.REFERENCE,
    "design": "At L19 exchange only list line (19 tokens). At L23 early is this same line, choices is all 24 displayed option tokens, tail is all 13 tokens after choices through final input. Verify prefix identity. Exclude padding.",
    "start_offset_index": START,
    **TESTS,
}


def rows():
    return prior.design.fresh(SEED, "routes")


def contract():
    return prior.design.seal(rows(), RULES)
