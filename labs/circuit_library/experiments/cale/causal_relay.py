"""Test routes to the response position after layer 21 candidate transfer."""

from experiments.cale import causal_factor as factor
from experiments.cale import causal_letter as letter
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

NAME = "relay-33"
SEED = 280073
weight = factor.weight
FORMS = factor.FORMS
GROUPS = {
    "22_23": (22, 23),
    "24_27": (24, 27),
    "28_31": (28, 31),
    "32_35": (32, 35),
    "36_39": (36, 39),
}
ARMS = (
    "base",
    "noop",
    "transfer",
    "scaled",
    "stop",
    "restore",
    *(f"{k}_{g}" for g in GROUPS for k in ("only", "except")),
)
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "selection": weight.LOCK,
    "arms": list(ARMS),
    "groups": {g: list(x) for g, x in GROUPS.items()},
    "transfer": "48 fresh list pairs x languages x source swap x choice swap x rank as factor-31. At layer 21 swap heads 30,31 with the opposite-rank run only at the two physical final digit positions of the candidate numbers. Compare the same norm on the other two final digits (error <3%).",
    "test": "For layers 22..39 force attention output at actual final position only. For stop use clean outputs at all layers, restore use changed at all. Require exact original and changed final scores. For only use changed outputs at one band, clean elsewhere. For except do the reverse. Each branch starts with changed candidate outputs at 21. Use no scores for band selection. This measures contributions to final-position inputs, not the point where computation originates.",
    "criterion": "Native eligibility and transfer minus absolute matched control like factor-31, all effects positive per rank, layout, template and pooled lower 95% >0. For each band require both only minus base and transfer minus except positive in each stratum and pooled lower 99% >0 (five bands, 10000 stratified paired-list draws). Require agreement in both languages. Additionally designate a majority band if both contrasts reach half the total per language. Keep interactions. No claim of natural exclusive path.",
}


def rows():
    return factor.generate(SEED, False, factor.SEED, letter.SEED)


def contract():
    data = rows()
    check(
        all(factor.render(r) == lab_plan.text(r) for r in data),
        "question format changed",
    )
    return RULES | {"rows": factor.place.prior.natural.digest(data)}
