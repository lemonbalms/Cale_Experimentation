"""Discovery at the last prompt position. Separate answer letter and slot."""

from experiments.cale import causal_erase as prior
from experiments.cale import lab_plan, preflight

NAME = "readout-39"
SEED = 280080
weight = prior.weight
FORMS = prior.FORMS
LAYERS = (28, 29, 30, 31, 36, 37, 38, 39)
FACTOR = {"slot": 2, "letter": 4}
ARMS = ("base", "noop", *(f"{k}{i}" for i in LAYERS for k in FACTOR))
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "selection": weight.LOCK,
    "arms": list(ARMS),
    "design": "48 new lists with printed-letter and number layouts. Natural runs. At only the last real prompt position transplant one layer attention output from another layout with the same question, rank and correct number. Independently change correct physical slot alone or correct letter alone among these three variables. All other layer inputs evolve freely. Donors differ in displayed context as well. No transfer at layer 21.",
    "ranking": "Exploration only. For each of the two factors, rank layers by the smaller across languages of mean movement toward opposite receiver answer minus absolute movement under other factor, absolute per item. Choose maximum, ties lower layer. Report sign and native eligibility including all layouts. Freeze both candidates before replication even if the strongest is weak. This does not establish a serial connection or dominance.",
}


def fresh(seed, *extra):
    p = prior.project
    return p.fit.fresh(seed, p.fit.SEED, p.SEED, prior.SEED, *extra)


def rows():
    return fresh(SEED)


def contract():
    data = rows()
    return RULES | {
        "rows": lab_plan.digest(
            [data, [prior.project.fit.factor.render(r) for r in data]]
        )
    }
