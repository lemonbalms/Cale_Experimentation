"""Cross-rank and cross-direction causal transfer at a fixed source and layout."""

from experiments.cale import causal_compass as screen
from experiments.cale import causal_conduit as design
from experiments.cale import preflight

NAME = "rolemap-76"
SEED = 280121
weight = screen.weight
project = screen.project
BATCH = 4
MODES = {"rank": 1, "side": 2, "joint": 3}
PREDICT = {
    "position": ("fixed", "fixed", "fixed"),
    "rank": ("flip", "fixed", "flip"),
    "answer": ("flip", "flip", "fixed"),
}
OPS = ("fixed", "flip", "rot_fixed", "rot_flip")
ARMS = (
    *design.REFERENCE,
    "both",
    "omit",
    "recover",
    "rot_both",
    "loss_ctrl",
    "loss_both",
    *(m + "_" + o for m in MODES for o in OPS),
)
FORM = "original"
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "heads": weight.LOCK,
    "arms": list(ARMS),
    "alignment": {k: list(v) for k, v in PREDICT.items()},
    "donor": MODES,
    "candidate": "compass-75 selected original/left, no right or four-way eligibility. Test left-count predictions, including errors on the right. Do not infer correct right-side performance. Require left eligibility for both endings in a fresh single-form screen (two sides, 97.5%), and left-count pattern above true four-way and right-count in both endings as compass. Signed movement: rank 1 receiver towards rightmost (effect of 4), rank 4 receiver towards leftmost (effect of 1), on either side. Require positive base margins towards left-count endpoints (95%).",
    "design": "New 48 lists, right and left, ranks 1 and 4, two endings, single-token controlled quartets from compass. With prompt unchanged swap post-L19 list + options across rank on the same side. At L23 relay only options or options + tail to clean, or clamp each to clean on swap. Reconstruct scores exactly, compare signed transmission and withdrawal with absolute 257-coordinate control effects (per item norm errors below 3% after BF16).",
    "mapping": "For fixed receiver take change on donor options caused by its own L19 rank swap. Donor differs from receiver in rank, side or both. Re-index by staying fixed or exchanging the two displayed endpoint blocks of six tokens. Match each and its rotation to same-receiver choice shift norm. Over all three donor changes require signed movement above zero, above absolute own matched rotation and above alternative. Report alignment advantages alone separately. Position predicts never exchange. Rank predicts exchange when rank changes. Answer predicts exchange when ground truth changes. Test all with frozen signs, no fitting by individual model outcome. These comparisons decouple written rank and true answer but not chosen answer from a matching predictor.",
    "analysis": "All criteria must hold in both endings, both rank directions and both sides. Positive within both panels and paired stratified 10000-draw interval lower bound, 95% references and 98.333% for three hypotheses. Require signed source and both relay routes positive and over rotations, both clamp losses positive and over rotations, for causal alignment claims. Separately test simultaneous switches between the two endpoints on the SAME list in both rank directions above each own rotation, 95%, report strict winners and ties fail. No dropping reversed or failed items.",
}


def rows():
    return screen.fresh(SEED, "rolemap", [FORM])


def contract():
    return design.seal(rows(), RULES)
