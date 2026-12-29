"""Check correspondence at L21 before passing only its induced L23 display."""

from experiments.cale import causal_align as previous
from experiments.cale import preflight

NAME = "align21-65"
SEED = 280109
weight = previous.weight
project = previous.project
BATCH = previous.BATCH
MODES = previous.MODES
CROSS = tuple(k for k in previous.ARMS[9:] if k != "stay_ctrl")
ARMS = (*previous.ARMS[:9], "via", "hold_via", *CROSS)
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "selection": weight.LOCK,
    "arms": list(ARMS),
    **previous.PLAN,
    "site": "Fresh lists. Apply cross transfer after L21 linear-attention output projection on 24 choice tokens, before residual. The change in L21 comes only from the L19 list swap. At L23 send only the induced choice line to clean. Same document control as align-64 via L19 to L23 directly. No stay rotation. Same-layout L21 output on clean (via) and clamp to clean in swap (hold_via) must each have positive transfer and loss at 95% in every cell. Verify recomposition of the L21 tensor before continuing, and the L23 score replay. No claim of selective mediation without independent controls on the proposed content.",
}


def rows():
    return previous.expand(previous.design.fresh(SEED, "align21"))


def contract():
    return previous.design.seal(rows(), RULES)
