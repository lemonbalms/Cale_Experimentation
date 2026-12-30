"""Sensitivity study after measured sign reflections failed the source cosine gate."""

import json

from experiments.cale import lab_plan
from experiments.cale import pivot_port as port

ROOT = port.ROOT
SIDES = ("positive", "negative")
FAMILY = 2048
PLAN = {
    "prior": port.spec(),
    "sides": SIDES,
    "family": FAMILY,
    "reason": "386 sign reflections left high correlation at 38. Keep its failure. Use the SAME subjects and require the identical scores on every previously tested arm except the source control. Sensitivity, not an independent replicate.",
    "protocol": "Rotate each 2048-dimensional stream delta at layer 38 by mapping its two halves (x,y) to (-y,x), also taking the negative. Match the realized BF16 residual displacement by the 378 bisection. Withhold if a single evaluated row has relative norm error or absolute cosine over 0.03 for either direction. Preserve 386 mediator reflection checks. Jointly require both signs across JB and JD and both prompts. Keep separate 386 tests, same three strata, denominator 2048 for new comparisons. No fitted controls or changes to native arms.",
}


def spec():
    return {"plan": lab_plan.digest(PLAN), "prior": port.spec()}


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
