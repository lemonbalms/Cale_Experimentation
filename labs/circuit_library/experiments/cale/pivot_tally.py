"""Counterfactual routing loads for the complete set of screened strict errors."""

from experiments.cale import lab_plan
from experiments.cale import pivot_company as prior

ROOT = prior.ROOT
MODES = ("native", "swap", "first", "restore", "grid")
SIDES = ("screen", "company")
PLAN = {
    "parent": lab_plan.digest(prior.PLAN),
    "modes": MODES,
    "sides": SIDES,
    "population": "All 62 previously screened errors in the same 64-row pairs. Reused diagnostic cases, not a fresh accuracy estimate.",
    "intervention": "Hold 63 other incoming rows at their original native states on each side. Only the target state proceeds along each counterfactual path. The recipient recomputes its queries, expert indices and weights. Replace the target routed output by a calculation with zero peer inputs and zero peer weights. Supply only a histogram of 32256 peer routes per layer. Never supply donor answers or target states.",
    "swap": "Opposite histogram on layers 0 to 39.",
    "first": "Opposite histogram at layer 0 only. The subsequent target uses the original 63 peers and live routing.",
    "restore": "Compute the opposite histogram replacement, then overwrite it with a replay from the recipient histogram at each layer.",
    "grid": "Compute each expert on the 64 target positions in token order by batched matrix multiplication before selecting the original top eight and weighting. Same layout on both sides.",
    "decision": "Require both directions on every trial for sufficiency. Swapped states after each layer and the recorded letter scores, top two IDs and values must equal the opposite native condition. Restoration must reproduce own native states and scores. Compare first-layer-only versus all-layer transfer. Require identical grid states and scores across contexts, and disclose its independent accuracy. Keep ties separate.",
    "probe": "At layer zero verify equal target input, route IDs and weights. Compare gate and up projections in token-route order, and the final routed output before the shared path. Check that replay with both sets of peer counts reproduces these target projections and output.",
}


def trials(summary, job):
    return [
        (meta, [groups[0], groups[2]]) for meta, groups in prior.trials(summary, job)
    ]
