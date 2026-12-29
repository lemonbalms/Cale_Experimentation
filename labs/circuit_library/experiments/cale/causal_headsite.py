"""Where does H31 contribute to the relay across the 24 option tokens?"""

from experiments.cale import causal_bundle as prior
from experiments.cale import causal_conduit as design
from experiments.cale import preflight
from experiments.cale.causal_stats import check

NAME = "headsite-61"
SEED = 280104
weight = design.weight
project = design.project
LOCK = prior.LOCK
SITES = ("letter", "bracket", "space", "tens", "ones", "separator")
SETS = (*SITES, "whole")
ARMS = (
    *design.REFERENCE,
    *(op + "_" + k for k in SETS for op in ("put", "hold", "noise", "sham")),
    "replay_whole",
    "replay_parts",
)
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "ranking": LOCK,
    "arms": list(ARMS),
    "design": "Independent 48 lists. H31 chosen from headmap-59. Same L19 source and L23 display isolation as junction-58. Test L21 H31 at all choices, then each of six offsets repeated at all four options (letter, closing parenthesis, space, tens, ones, separator including final newline). Check token contents. Exact replay from whole or all six pieces. Rotate selected head channels by 71 (distinct from bundle-60), match norms after rounding, below 3% per direction on each background.",
    "primary": "Same prerequisites, panels and 10000 paired draws as junction-58, raw and control-subtracted transfer and loss. H31 whole replication with 95% interval. Six location tests Bonferroni 99.1667%. Report location claims only with a positive whole reference and baseline and source/relay checks.",
    "secondary": "For the ones position separately report its put and loss minus half the whole effect at 95%. Report the per-list difference of whole minus sum of all six separate effects for put and loss, without assuming linearity. No rank-one, permanent storage or generality claim.",
}


def validate(root):
    check(prior.subsets(root)["h1"] == [31], "unexpected head")


def rows():
    return design.fresh(SEED, "headsite")


def contract():
    return design.seal(rows(), RULES)
