"""Replicate the two roles of K15 and isolate the later output positions."""

from experiments.cale import causal_chunk as chunk
from experiments.cale import causal_length as length
from experiments.cale import causal_natural as natural
from experiments.cale import causal_wording as wording
from experiments.cale import lab_plan

NAME = "timing-25"
SEED = 280065
weight = chunk.weight
FORMS = chunk.FORMS
REGIONS = ("choices", "tail", "digits", "separators")
ARMS = chunk.ARMS + REGIONS
RULES = chunk.RULES | {
    "seed": SEED,
    "arms": list(ARMS),
    "design": "Repeat chunk-22 on 48 independent pairs using identical prompts except the new lists. Preserve all original criteria. Independently change one role of key 15 or both, then split temporal readouts again. No signals or fitted axes from natural-23 or wording-24.",
    "readouts": "At heads 30/31 after changing key at first option digit only, split later outputs into rest of options (relative offsets 1..19) vs post-option tokens from newline through actual last token. Split rest of options into the remaining 7 digits vs the 12 intervening label, punctuation and spacing tokens. Assert actual decoded structure for every batch and exact output recombination at both splits.",
    "timing": "After original role and later-over-first replicate, test which of options or suffix dominates later; if options win then compare digits vs intervening tokens. For each split require total, winner and winner minus other positive per panel, rank, form and pooled lower paired 95% >0 per language, both languages agreeing. Other comparisons descriptive. Report interactions and correct counts. This locates contributing readouts, not all computations within a region.",
}


def rows():
    return length.inputs(SEED, *natural.PREVIOUS, natural.SEED, wording.SEED)


def contract():
    data = rows()
    return RULES | {
        "rows": lab_plan.digest(data),
        "prompts": lab_plan.digest([lab_plan.text(r) for r in data]),
    }
