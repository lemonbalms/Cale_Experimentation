"""Test frozen subsets of heads and routed experts on held-out lists."""

from experiments.cale import causal_headmap as prior
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

NAME = "bundle-60"
SEED = 280103
weight = prior.weight
project = prior.project
LOCK = "7634df1c11046e56e8572110ed287e94566c7f8c37e56231d2fa11b734a870e5"
HEADS = ("h1", "h2", "h4")
EXPERTS = ("e1", "e4", "e16")
SETS = (*HEADS, *EXPERTS)
REFERENCE = prior.prior.prior.REFERENCE
ARMS = (
    *REFERENCE,
    *(op + "_" + s for s in SETS for op in ("put", "hold", "noise", "sham")),
    "replay_h4",
    "replay_e16",
)
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "ranking": LOCK,
    "arms": list(ARMS),
    "design": "Fresh 48 lists, same protocol and references as junction-58. Top 1, 2 and 4 L21 heads from headmap-59. Intervene before output projection on 24 choice tokens at the selected 128-channel blocks only. Separately top 1, 4 and 16 L22 experts by weighted change energy. Swap the chosen contributions to the routed sum before adding shared expert, holding other contributions and route weights as observed on each side. No rerouting or renormalization. Missing route counts as zero. Verify clean and swapped sum reconstruction. Replay selected components after clamping h4, e16 and require relay score equality.",
    "controls": "At the same tokens, rotate the actual delta in the selected head coordinates by 37 or the routed output by 257, then norm match per example on each background after BF16 with <3% error. Zero delta stays zero. Record counts of affected tokens for expert interventions.",
    "tests": "Both directions and endings. For each of six subsets require positive transplant and relay loss from clamping, each also exceeding absolute matched perturbation on its own background. Two-sided Bonferroni 99.1667% intervals (0.05/6) on 10000 paired stratified list resamples and positive means in each panel. Also require junction-58 source, relay and baseline reference tests. Report strict winners separately. No claim of uniqueness, storage or generalization.",
}


def subsets(root):
    r = preflight.read(root / prior.NAME / "report.json")
    check(lab_plan.digest(r) == LOCK, "head or expert selection changed")
    return {k: r["heads" if k in HEADS else "experts"][: int(k[1:])] for k in SETS}


def rows():
    return prior.prior.prior.fresh(SEED, "bundle")


def contract():
    return prior.prior.prior.seal(rows(), RULES)
