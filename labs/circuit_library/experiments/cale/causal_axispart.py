"""Decompose the changes caused by the same three L18 weight ablations."""

from experiments.cale import causal_writeredit as parent

prior = parent.prior
NAME = "axispart-108"
SEED = 280162
BATCH = 4
weight = parent.weight
project = parent.project
HEADS = parent.GROUPS
PARTS = ("parallel", "residual")
OPS = ("send", "repair")
ROT = ("rot1", "rot2")
PARENTS = {
    "writeredit-106": "40d1b83bcbd750c4fef38d8cf8f50788baf6afe220b9f0936b7dcc6c3eb89666",
    "writercheck-107": "1bc360d796e3c03ffd81df7b0e5b6ece78ec6c8d1378516de4e643e820e70d2f",
}
ARMS = parent.ARMS + tuple(
    f"{op}_{part}_{which}" for op in OPS for part in PARTS for which in HEADS + ROT
)
RULES = {
    k: parent.RULES[k]
    for k in ("model", "fit", "basis", "writer", "design", "transport")
} | {
    "parents": PARENTS,
    "seed": SEED,
    "tokens": prior.fit.HASHES[SEED],
    "arms": list(ARMS),
    "separation": "At L19 post-layer, use all 43 list and option states. For each independently ablated head, compute D=removed-clean in float64, parallel A=(D dot mu)/(mu dot mu)*mu with the fixed gridfit-91 R1 mu and residual B=D-A. No other fit. Send A or B alone into clean and separately subtract A or B from the full ablated state. Keep every other site unchanged on the recipient. Require reconstruction of the full change and exact BF16 replay states and final scores, repeat matrix restoration. Record BF16 distortion of the individual parts, orthogonality and projection leakage.",
    "controls": "For the target head each send or repair has two rotation arms. Within each token stably order BF16 coordinates by absolute background. Within each tie group rotate sign-aligned actual intervention by floor(n/3) or ceil(2n/3) mod n, using shifts +1 and -1 if n is 2. Singletons remain fixed. Realized BF16 edit norms must agree to 1e-9 relative or better. Log cosines and unmatched mass. The other 2 heads undergo identical decomposition. Never filter sites or items by outcomes.",
    "evaluation": "Question R1. Per list and ending compare the physical last minus first logit gap on 부터 minus 에서. Loss is original minus send or repair minus full removal. For each part require a positive native contrast and positive signed loss for BOTH send and repair, each exceeding the absolute corresponding per-list loss for each of two rotated edits and each matched head. Also report specificity (R1 loss less mean absolute loss of other three receivers, vs zero and both kinds of controls on that contrast). Report raw for each suffix. Secondary behavioral outcome uses last-only=+1, first-only=-1, other and tie=0 on the same contrasts and same threshold, conditional on both score effects. Separately record actual A-D choices and ties, changed counts and recovery. Compare parts directly using the identical test on paired differences, gated on dominant part passing. A passing component is not equivalent to a causal effect of complete weight ablation. Recheck L19 projection loss against both heads and require it before any component claim.",
    "decision": "Ten claims: projection loss and its specificity, two components times three (logit, specificity, signed winner), two logit dominance directions. Per comparison: 10000 paired bootstrap draws stratified on two fixed panels of 24 lists, Bonferroni two-sided 99.5% CI lower limit and both means strictly positive, both endings and both trials separately. Carry only a replicated score component to a fresh L23 37-site test. If none replicate, split joint L18 writing and L19 MoE compensation. Never declare absence from a failed threshold.",
}


def rows():
    return prior.fit.fresh(SEED)


def contract():
    return prior.fit.prior.screen.design.seal(rows(), RULES)
