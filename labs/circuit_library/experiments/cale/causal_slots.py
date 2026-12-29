"""Separate token groups that update the layer-21 state."""

from experiments.cale import causal_weight as weight
from experiments.cale import causal_write as write
from experiments.cale import lab_plan, preflight

NAME = "slots-13"
SEED = 280052
PARTS = (
    "whole",
    "pre",
    "active",
    "text",
    "list",
    "rest",
    "digits",
    "other",
    "early",
    "late",
    "sep",
    "tail",
)
ARMS = (
    "base",
    "question",
    "ignored",
    *(f"{v}-{k}" for v in ("hold", "send") for k in PARTS),
    "noop",
)
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "selection": weight.LOCK,
    "arms": list(ARMS),
    "design": "Interchange position-aligned K,V,G,B at the post-convolution scan input, layer 21. Only project changes from the four selected value heads on the receiver. Index 1 vs 2 from right, same 19th-index cut. 48 fresh bilingual lists with two record IDs, alternate templates and shuffled choices.",
    "parts": "Whole prefix = pre (up to ordinal inclusive) + active (after ordinal until first option value). Active = text (before digits) + list (inclusive first through last digit) + tail. Rest = text + tail. List = digits + internal separators. Other = active excluding digits. Early = digits of first two list entries. Late = digits of last two entries. Require pre exact null and whole equal active.",
    "tests": "Serial hypotheses: list vs absolute rest relative to whole, digits vs absolute other relative to whole, late vs absolute early relative to digits. At each step require all earlier tests, preferred original answer on average, positive effect in each panel and direction, effect at least half reference mean per panel and lower paired 95% bounds above zero against absolute alternative and absolute record shift. Require both languages and both hold and send. 10000 paired stratified draws. Remaining contrasts descriptive only.",
    "limits": "Token roles refer to scan steps, not raw token identity. No inference of task specificity, magnitude matching, positional invariance or memory storage.",
}


def rows():
    return write.fresh(SEED, write.SEED)


def contract():
    return RULES | {"rows": lab_plan.digest(rows())}
