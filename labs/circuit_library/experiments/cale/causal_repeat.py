"""Independent direct replication of all endpoint necessity tests."""

from experiments.cale import causal_conduit as design
from experiments.cale import causal_necessity as prior

NAME = "repeat-72"
SEED = 280117
weight = prior.weight
project = prior.project
PARTS = prior.PARTS
ARMS = prior.ARMS
RULES = prior.RULES | {
    "seed": SEED,
    "replication": "Same design, arms, two rotations, five components and simultaneous tests as necessity-70. Require opposite to pass full, removal and dual switch criteria again on the new sample for a replicated component. Report failures without pooling scores, lowering thresholds or selecting receivers.",
}


def rows():
    return design.fresh(SEED, "repeat")


def contract():
    return design.seal(rows(), RULES)
