"""Cross emitted answer letter with physical slot and selected number."""

from experiments.cale import causal_factor as p
from experiments.cale import lab_plan

NAME = "letter-32"
SEED = 280072
weight = p.weight
FORMS = p.FORMS
FACTORS = ("rank_value", "slot", "letter")
ARMS = p.ARMS
RULES = p.RULES | {
    "seed": SEED,
    "factors": list(FACTORS),
    "design": "48 additional disjoint lists. Source list fixed, independently swap the two candidate numbers among their physical slots and the letters printed beside those two slots. Score original A-D tokens in canonical order. Same heads 30/31, only last digit at the two physical candidate sites. Same paired tests and exact controls as factor-31.",
    "factorial": "f1 changes requested rank and selected value together while keeping slot and answer letter; f2 changes physical slot alone; f4 changes assigned answer letter alone. f7 reverses rank at fixed layout. Cross all combinations, calculate all three average marginal effects. Distinguish label vs slot only if baseline and signed criteria hold in both languages. In particular, swapped-letter trials must be answered above chance with positive advantage.",
}


def rows():
    return p.generate(SEED, True, p.SEED)


def contract():
    data = rows()
    return RULES | {"rows": lab_plan.digest([data, [p.render(r) for r in data]])}
