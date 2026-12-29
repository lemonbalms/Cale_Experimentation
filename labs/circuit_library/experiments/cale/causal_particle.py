"""Confirm the unexpected '에서' effect of segment-49 on disjoint prompts."""

from experiments.cale import causal_segment as previous
from experiments.cale import lab_plan, preflight

NAME = "particle-51"
SEED = 280093
weight = previous.weight
project = previous.project
ARMS = previous.ARMS
MODES = previous.MODES
RULES = {
    "model": preflight.REVISION,
    "seed": SEED,
    "selection": weight.LOCK,
    "basis": project.LOCK,
    "arms": list(ARMS),
    "design": "48 fresh lists using the same constraints, text, answer permutations and decoding checks as segment-49. Split the particle only vs native, noun split and direction split. The last two controls are length matched. Intervention diagnostic only, not a natural tokenizer.",
    "primary": "Right first. Against every control require positive strict right accuracy gain, positive gain in both-sides-correct on same list, positive right and across-side mean correct minus opposite logit gains. Positive means paired 95% lower and two panel means above zero, 10000 resamples as recenter-45. Report left loss and second rank separately. No endpoint screening.",
    "path": "From particle split send L21 H30/31 at four last digits to the two matched controls, reverse from direction split to particle. Native diagnostic only. Test full, fixed English direction, direction minus absolute matched orthogonal, and full minus complement all positive with same criterion on right for all three transfers. Also report across-side test separately and two-way strict endpoint switches vs random on the direction pair. Require exact reconstruction and same control constraints as segment-49.",
}


def rows():
    data = previous.rows(SEED)
    for r in data:
        r["id"] = r["id"].replace("segment-", "particle-")
    return data


def contract():
    data = rows()
    return RULES | {
        "rows": lab_plan.digest([data, [project.fit.factor.render(r) for r in data]])
    }
