"""221. Identify arithmetic dependence on later positions within a singleton."""

from experiments.cale import hinge_plan as old
from experiments.cale import lab_plan

SEED = 280394
N, LENGTH = 54, 94
MODES = ("native", "swap", "back", "zero", "split", "fixed")
FIELDS = ("input", "index", "weights", "expert", "layer")
PAIRS = {
    "native": ("0.native", "1.native"),
    "split": ("0.split", "1.split"),
    "fixed": ("0.fixed", "1.fixed"),
    **{
        f"{side}.{m}": (f"{side}.{m}", f"{side ^ (m == 'swap')}.native")
        for side in (0, 1)
        for m in ("swap", "back", "zero")
    },
}
RULES = {
    "parent": lab_plan.digest(old.inputs()[str(SEED)]),
    "templates": "Reuse 219a lists 0..23, first-slot target and front label swap only. One sentence per call, all 94 tokens intact. Prefix = positions 0..53 before either label. No selection of correct cases.",
    "modes": list(MODES),
    "compare": PAIRS,
    "fields": list(FIELDS),
    "location": "Measure all 40 outputs. At first prefix disagreement trace the input, ordered top-8 indices and weights, gate/up, product, down projection, weighted sum and layer output. Require a difference in gate or up before claiming first-projection localization. Record whether routing loads differ, zeroing all suffix values with the same indices reproduces both sides and a per-row reference agrees between contexts.",
    "exchange": "Use the other native suffix histogram as zero padding for the live recipient prefix expert calculation at every layer. Never transfer suffix activations. In back recompute with own histogram immediately after using the other one. In zero use own histogram alone. Suffix expert outputs are always live for these runs.",
    "require": "Exact count mediation needs a native prefix difference and exact opposite (swap), own (zero/back) prefix states, routing identities, expert inputs, weights and outputs at every layer, plus matching A-D prefix probes at position 53, in both directions on all 24. Back and zero must restore all final four answer scores to own. Swap is not predicted to reproduce the other answer, whose suffix differs. Report answer scores separately.",
    "controls": "Split executes prefix-only routed projections for the first 54, using ordinary full-length calls for everything else. Fixed computes a 94-row matrix for every expert, at every layer, then gathers the same selected experts and applies the original routing weights. Exact prefix invariance requires zero discrepancies in every field at every layer and all four probe scores. Report both independently. Only fixed is eligible for later experiments, requiring invariance and >=18/24 sole correct in each direction. Do not replace the original backend for the diagnostic arms.",
    "independence": "Any failure of exactness is reported separately. No extrapolation to other implementations. A subsequent study must repeat the numerical control and check original accuracy over new lists before causal edits.",
}
