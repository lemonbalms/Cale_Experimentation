"""Independent confirmation of joint routing, with conditional cuts of the tail."""

from experiments.cale import causal_combined as prior
from experiments.cale import causal_conduit as design

NAME = "terminal-71"
SEED = 280116
weight = prior.weight
project = prior.project
START = prior.START
CUTS = ("prefix", "last")
ARMS = (*prior.ARMS, *(op + "_" + k for k in CUTS for op in ("cut", "sham")), "recover")
RULES = prior.RULES | {
    "seed": SEED,
    "arms": list(ARMS),
    "replication": "Independent replication of combined-69 including all prior tests. Require joint L19 score and dual switch advantage, L23 choices + tail (pair_early) primary, advantage over each single and switch support. Additionally test dual switch advantage of pair_early vs each singleton, separately for each ending with paired 97.5% bounds and positive means in each panel. Require identical switch definition from baseline without exclusions.",
    "conditional": "On the induced L23 choices + tail only with L23 list clean, clamp either the 12 tokens before final input in tail, or the single final input, to clean. Norm-match their removal rotations (257, max error 3%). Reassemble and require exact states and A-D scores. Require signed score loss and loss over absolute control, each ending and direction, for conditional effect. Separately require strict dual switch frequency under intact and rotated removal both exceed cut frequency on both endings. Paired intervals at 97.5% over two cuts, positive panel means. Interpret only when replication passes. No claim about necessity outside the joint route.",
}


def rows():
    return design.fresh(SEED, "terminal")


def contract():
    return design.seal(rows(), RULES)
