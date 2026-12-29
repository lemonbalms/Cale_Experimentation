"""Separate explicit answer formatting from the chat template before readout."""

from experiments.cale import causal_combined as prior
from experiments.cale import causal_conduit as design

NAME = "boundary-73"
SEED = 280118
weight = prior.weight
project = prior.project
CUTS = {"prefix": (0, 12), "last": (12, 13), "instruction": (0, 6), "template": (6, 12)}
TOKENS = (
    "Answer",
    " with",
    " one",
    " letter",
    " only",
    ".",
    "<|im_end|>",
    "\n",
    "<|im_start|>",
    "assistant",
    "\n",
    "<think>",
    "</think>",
)
ARMS = (
    *design.REFERENCE,
    "both",
    "tail",
    "rot_both",
    "rot_tail",
    "recover",
    *(op + "_" + k for k in CUTS for op in ("cut", "sham", "second")),
)
RULES = {
    "seed": SEED,
    "model": prior.RULES["model"],
    "heads": weight.LOCK,
    "arms": list(ARMS),
    "reference": prior.RULES["reference"],
    "tokens": list(TOKENS),
    "cuts": {k: list(v) for k, v in CUTS.items()},
    "design": "Joint L19 list + choices. Keep only the L23 options and the following 13 tokens on clean (both). Additionally transfer only options (relay), or only tail. Require both above absolute 257-coordinate rotation and above each single in score (each of four cells) and strict dual switch frequency (each ending) with positive panels and 97.5% paired lower bounds as terminal-71. Same simultaneous switches among mirror original and target omission, denominator 48, ties fail. Require reference. Report all counts.",
    "conditional": "On both, separately clamp the first 12 tail tokens, last token, first six literal instruction tokens, or following six chat template tokens to clean. Rotate each clamp at 257 and 911 and norm-match within 3% per input after BF16. Rebuild both from complementary cuts, require exact state and scores. For each cut require paired positive loss and loss over larger per-item absolute sham effect in each of four cells. Require dual switch frequency under both and under each sham higher than under cut in both endings. Both panels and paired 98.75% lower bounds for four cuts, 10000 within-panel bootstrap draws. Claim split only with reference and prefix positive. Test each six-token group over its sibling with positive signed loss difference and dual switch loss difference at the same thresholds. No claim of permanent storage or a semantic role of any token.",
}


def rows():
    return design.fresh(SEED, "boundary")


def contract():
    return design.seal(rows(), RULES)
