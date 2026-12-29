"""Prospective larger behavioral test of a promising but unconfirmed wording."""

from experiments.cale import causal_compass as screen
from experiments.cale import causal_conduit as design
from experiments.cale import preflight

NAME = "anchors-80"
SEEDS = (280125, 280126, 280127, 280128)
weight = screen.weight
project = screen.project
ARMS = screen.ARMS
BATCH = 8
FORM = "edge"
RULES = {
    "model": preflight.REVISION,
    "seeds": list(SEEDS),
    "arms": list(ARMS),
    "heads": weight.LOCK,
    "candidate": "No right-side form passed compass-75. This is a separate, post-screen hypothesis. Choose the form with the largest smaller-of-two-endings count of strict four-way success (edge, 13 and 15 out of 48). Do not change the original selection or reuse its lists.",
    "design": "Independent 192 lists across 8 panels of 24 option permutations. Left and right, 1 and 4, both endings. No internal edits. Retain the conservative compass-75 thresholds with 12-comparison correction even though there is one new candidate. In each ending and each side require positive gold-over-other margins and strict accuracy above 25% per rank, joint correct above 25%, joint correct above reversed. Also require four-way joint success above 1/16 in each ending. Each criterion needs positive mean on every panel and positive two-sided 99.5833% lower bound using 10000 list draws within panel (seed 280125). No early stopping, conditioning on correctness or pooling with prior data. If unsupported, no causal claim of successful side generalization.",
}


def rows():
    return [
        r | {"block": r["block"] + 48 * j, "panel": r["panel"] + 2 * j}
        for j, seed in enumerate(SEEDS)
        for r in screen.fresh(seed, f"anchors{j}", [FORM])
    ]


def contract():
    return design.seal(rows(), RULES)
