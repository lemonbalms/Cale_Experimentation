"""One fixed direction fitted only on separate right-first pairs."""

from experiments.cale import causal_flow as prior
from experiments.cale import causal_template_report as fit

NAME = "carrier-89"
SEED = 280138
BATCH = 8
weight = prior.weight
project = prior.project
DIGEST = "80f7f8f0e610bb2bf7fbb6db941e3b0077521f4a3e65a9709639fb2b009860ec"
CONTROLS = tuple(
    key + "_" + v for key in ("source", "axis", "remove", "fixed") for v in ("a", "b")
)
ARMS = ("base", "noop", "send", "axis", "rest", "fixed", "recover", *CONTROLS)
RULES = {
    "seed": SEED,
    "model": prior.RULES["model"],
    "heads": weight.LOCK,
    "arms": list(ARMS),
    "fit_rules": fit.FROZEN,
    "direction_hash": DIGEST,
    "design": "New 48 lists with 24 option permutations twice, no-끝 minimal pairs in both directions on both sides, ranks 1 and 4, both endings. All prompts including failures. Repeat the pre-existing behavior criteria per rank. One vector across all L19 list + printed option coordinates from template-88. Independent fit on right-first. No refit.",
    "intervention": "Full 43-token swap. Axis: orthogonal projection of the paired donor change onto the single fitted vector (one scalar per input). Rest: remove that same component from the full donor. Algebraic reconstruction before BF16 must yield exact donor and all scores. Fixed: add the same discovery mean for each 에서 prompt, subtract for each 부터 prompt. No current paired donor, answers or ranks used to construct the fixed edit. Two norm-matched rotations 257 and 911 within each token, error <3% on realized BF16 change, for each edit. Removal controls start at full donor.",
    "score": "Right side, positive correct-minus-opposite shift for receiving 에서 and negative for receiving 부터. Evaluate each ending and sign separately. For full, axis, removal loss (full minus rest), fixed: require positive signed right, above both absolute controls, and above signed left. For axis, removal and fixed additionally require above half full signed effect, tested paired. 10000 stratified paired draws, positive means in both panels and lower bound of 98.75% interval (two ranks x two claims). Rank one primary, rank four generalization. Claim dominant projected component only if behavior, full, axis and removal all pass. Separately evaluate fixed steering with behavior and full required. Both experiments independently. No requirement that fixed steering always improve accuracy.",
    "strict": "Count right endpoint mirror on 에서 and gold on 부터 in the same list, exchanged by full in both receivers. For axis require both exchange, original winners on rest, and swapped again on recovery. For fixed require both exchange by fixed without a paired donor. Also require original winners retained by both corresponding additive controls and source controls; for axis require removal controls retain both swapped. Ties or third answers fail. Require shared qualifying lists across endings in both panels in both studies per rank to claim consistent individual switches. Report full scores and orientation, energy per prompt. Exact reconstruction is an implementation check, not a storage claim.",
}


def rows():
    return prior.fresh(SEED, "carrier")


def contract():
    return prior.screen.design.seal(rows(), RULES)
