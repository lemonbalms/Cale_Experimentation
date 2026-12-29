"""Discovery of individual heads by intervention and routed experts by energy."""

from experiments.cale import causal_junction as prior
from experiments.cale import preflight
from experiments.cale.causal_stats import check

NAME = "headmap-59"
SEED = 280102
BATCH = 2
weight = prior.weight
project = prior.project
HEADS = tuple(range(32))
ARMS = (
    *prior.prior.REFERENCE,
    *(op + "_" + str(h) for h in (*HEADS, "all") for op in ("put", "hold")),
)
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "ranking": prior.LOCK,
    "arms": list(ARMS),
    "design": "Discovery only on new lists. Top attention and top MoE from conduit-57. Same L19 line swap and pure L23 choice relay as before. Send and clamp each L21 linear-attention 128-channel head separately just before output projection on all 24 choice tokens. Also intervene on all heads together. Score both natural endings and directions.",
    "selection": "Order heads by minimum of mean put and mean relay minus hold across four transfer cells, ties lower index. Preselect top two and top four for new lists. At L22 record weighted post-down expert contributions by expert ID. Missing route means zero. Rank routed experts by total squared change from clean to L19 swap on displayed choices, ties lower ID. Freeze top 1, 4, 16 without using correctness. Expert ranking is observational.",
}


def layers(root):
    s = prior.selected(root)
    check(s["a"] == "attn21" and s["m"] == "moe22", "invalid candidates")


def rows():
    return prior.prior.fresh(SEED, "headmap")


def contract():
    return prior.prior.seal(rows(), RULES)
