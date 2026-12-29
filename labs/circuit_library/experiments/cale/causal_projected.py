"""Re-evaluate L21 mediation controlling the norm after the real projection."""

from experiments.cale import causal_conduit as design
from experiments.cale import causal_within as prior
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

NAME = "projected-63"
SEED = 280106
weight = design.weight
project = design.project
LOCK = "dbd31125b5b5a558bc60a02d8f42e58ad2a348457cc14cb4030e30fc99d77db1"
SETS = ("four", "whole")
PRE = ("raw37", "raw71")
POST = ("fix37", "fix71", "perm1", "perm2")
PERM = (81371, 94171)
ARMS = (
    *design.REFERENCE,
    *(op + "_" + k for k in SETS for op in ("put", "hold", "replay")),
    *(
        op + "_" + k + "_" + t
        for k in SETS
        for t in (*PRE, *POST)
        for op in ("noise", "sham")
    ),
)
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "ranking": LOCK,
    "arms": list(ARMS),
    "permutation_seeds": list(PERM),
    "design": "Fresh 48 lists. Replicate four heads and whole L21 attention before actual output projection. L19 source and isolated L23 relay as junction-58. Repeat within-37 and within-71 raw matched per head. Log control to real norm ratios before and after the actual output map per prompt and background. Replay clamped subsets and check relay identity. Whole projected transfer must match send at these positions.",
    "controls": "At L21 projected output, match per prompt across 24 choice tokens and output channels. Rescale the real projected raw37, raw71 perturbations to the norm of the corresponding projected put or hold. Also permute the true projected delta coordinates with two fixed NumPy default_rng permutations on the output axis, then match after rounding. All norm errors below 3%. Use the same signs and sites as within-62.",
    "primary": "Source and relay references as junction-58. For each of four and whole, require positive transfer and clamp loss, and both above the absolute effects of EACH of four post-projection controls. Both endings and directions, each panel mean and two-sided 97.5% lower bound positive (Bonferroni for two alternatives, 10000 paired stratified resamples). No promotion of raw results.",
    "secondary": "Report the same verdict separately for both raw controls. Summarize per-prompt norm ratios. Compare mean absolute effect of 71 minus 37 before and after rescaling with 95% intervals. Do not infer a difference from crossing thresholds or uniqueness from passing.",
}


def subsets(root):
    r = preflight.read(root / prior.NAME / "report.json")
    check(lab_plan.digest(r) == LOCK, "changed prior")
    return {"four": r["subsets"]["four"], "whole": list(range(32))}


def rows():
    return design.fresh(SEED, "projected")


def contract():
    return design.seal(rows(), RULES)
