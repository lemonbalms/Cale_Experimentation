"""Independent lists for the complete matrix and recovery comparison."""

from experiments.cale import causal_rankweight as prior

NAME = "rankreplay-79"
SEED = 280124
BATCH = prior.BATCH
ARMS = prior.ARMS
weight = prior.weight
project = prior.project
RULES = prior.RULES | {
    "seed": SEED,
    "replication": "Independent full repeat of rankweight-78, with identical positions, matrix blocks and statistical tests. Require each criterion independently in both runs. Do not pool lists or count recovery without a verified native loss.",
}


def rows():
    return prior.mapping.screen.fresh(SEED, "rankreplay", [prior.mapping.FORM])


def contract():
    return prior.design.seal(rows(), RULES)
