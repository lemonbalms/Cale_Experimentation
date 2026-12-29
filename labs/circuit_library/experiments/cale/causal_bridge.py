"""Location-conditioned attention interventions on held-out lists."""

from experiments.cale import causal_layout as layout
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

NAME = "attention-path-3"
SEED = 280037
ARMS = (
    "base",
    "question",
    "hold",
    "send",
    "hold_linear",
    "hold_full",
    "hold_mlp",
    "restore",
)
RULES = {
    "revision": preflight.REVISION,
    "seed": SEED,
    "arms": list(ARMS),
    "source": "Swap the state after the changed digit up to (excluding) the first differing option token at cut 19, within each layout.",
    "path": "At layers 20 through 27 inclusive intervene on attention outputs at option and later positions. Hold them at clean values in the question swap, or send swap-run values into the clean run. Only hold_linear and hold_full use individual attention families. Hold_mlp clamps instead the MLP output at the same positions.",
    "control": "At cut 27 hold suffix state must equal base; send suffix must equal question-swap. Recombine send suffix with held question prefix and require exact question-swap scores. Also test code and unused digit.",
    "primary": "English position, list-clustered paired 95% CIs. Require question minus base, question minus hold, and send minus base all positive with lower bound above zero after subtracting absolute corresponding ignored-digit effect. Require each raw effect positive both directions. Diagnostics for code and individual components only.",
    "draws": 10000,
}


def items():
    rows = layout.items(SEED)
    old = {tuple(sorted(r["options"])) for r in layout.items() + layout.t.prompts()}
    check(not any(tuple(sorted(r["options"])) in old for r in rows), "list reuse")
    return rows


def contract():
    return RULES | {"rows": lab_plan.digest(items())}
