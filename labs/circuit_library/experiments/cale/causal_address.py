"""Can a fixed, answer-blind push at each site favor its printed label?"""

from experiments.cale import causal_column as previous
from experiments.cale import lab_plan, preflight

NAME = "address-41"
SEED = 280082
weight = previous.weight
project = previous.project
FORMS = project.FORMS
MODES = ("plus", "minus", "randp", "randm")
ARMS = ("base", "noop", *(f"{k}{i}" for i in range(4) for k in MODES))
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "selection": weight.LOCK,
    "basis": project.LOCK,
    "arms": list(ARMS),
    "design": "48 new lists, two right ranks, four layouts. In isolation at each of the four physical final digits, add or subtract exactly the same vector: mean of the two language-specific unnormalized choice directions from discovery. Fixed signs, magnitude and sites for every item. No use of language, answer, rank, other example, scores or candidate set to intervene. One fixed orthogonal Gaussian vector, seed 280082, positive and negative matched within 3% norm after casting for each item/site/sign.",
    "effects": "At each manipulated slot, take the score of the printed letter less the mean of the other three. Define push as plus minus base, pull as base minus minus. Test both positive; each above magnitude of its corresponding random effect. Average sites only within each row. Separately assess candidates (last two list numbers) and distractors with identical criteria. Report raw four-choice transitions.",
    "binding": "On layouts with swapped candidate letters only, average over two candidate positions. Test push and pull specifically on printed letter minus the usual A-D letter for that position, each versus absolute matched random. Thus the requested question can stay identical. Label binding requires positive tests in every applicable layout, template, rank and language.",
    "criteria": "Apply native gate to all layouts as project-37. Every required contrast: stratified 10000 paired-list draws, pooled lower 95% above zero, positive per template, rank, applicable layout, AND pooled mean at each physical site positive. Each endpoint reported separately. This is a fixed causal stimulation test, not detection of which position the model spontaneously selects.",
}


def rows():
    return previous.earlier.fresh(SEED, previous.earlier.SEED, previous.SEED)


def contract():
    data = rows()
    return RULES | {
        "rows": lab_plan.digest([data, [project.fit.factor.render(r) for r in data]])
    }
