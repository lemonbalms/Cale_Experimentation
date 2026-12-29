"""Frozen test of role alignment under the independently supported edge wording."""

from experiments.cale import causal_rolemap as prior

NAME = "targetcheck-82"
SEED = 280130
weight = prior.weight
project = prior.project
BATCH = prior.BATCH
ARMS = prior.ARMS
FORM = "edge"
RULES = prior.RULES | {
    "seed": SEED,
    "wording": prior.screen.FORMS[FORM],
    "candidate": "After a passed independent 192-list confirmation of edge (anchors-80), apply the rolemap-76 procedure with TRUE gold on both sides. Positive is towards the competing endpoint, i.e. the true target for the other rank. Never condition on a correct baseline. Require positive native true-gold margin lower bounds and both panel means in every cell (95%), plus a successful two-side local screen (97.5%, both endings), for a full mechanism claim. Report randomized orientation tests, the predeclared relative signatures and conditional causal effects even if local behavior misses. Use the older cohort only as a separate screen, not for inference here.",
    "replication": "Test the same thresholds in targetmap-81 and targetcheck-82. Require each independently, no pooling. The signed route effects do not constitute a correct answer circuit without behavioral support.",
}


def rows():
    return prior.screen.fresh(SEED, "targetcheck", [FORM])


def contract():
    return prior.design.seal(rows(), RULES)
