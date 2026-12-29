"""Parameter dependence of the natural K15 signal at the first answer digit."""

from experiments.cale import causal_natural as natural
from experiments.cale import causal_natural_lock as center
from experiments.cale import causal_timing as timing
from experiments.cale import lab_plan, preflight

NAME = "kernel-26"
SEED = 280066
weight = natural.weight
FORMS = natural.FORMS
KEY = "model.language_model.layers.21.linear_attn.conv1d.weight"
TARGET = 15
MATCH = 0
SCALED = 12
ARMS = (
    "base",
    "noop",
    "lag",
    "other",
    "scaled",
    "permute",
    "current",
    "earlier",
    "first",
    "except_first",
    "prefix",
    "suffix",
    "restore",
)
RULES = {
    "model": preflight.REVISION,
    "selection": weight.LOCK,
    "seed": SEED,
    "arms": list(ARMS),
    "center": center.CENTER,
    "parameter": KEY,
    "design": "48 new matched list pairs like natural-23. No donor, no answer labels for editing. Right-count vs direct lookup with identical choices and gold. Assess each language separately and require agreement.",
    "intervention": "Zero all 128 previous-token (lag 1) filter coefficients of K15 for the entire input. Save their 128 BF16 words separately from checkpoint before scoring. Rebuild that kernel from the zeroed version and the saved values, check tensor, operator outputs and all logits exactly. Keep live weights immutable. Also cyclically permute these 128 weights, ablate K15 lag 0 or 2 separately.",
    "control": "From checkpoint norms only: K0 lag 1 has nearest L2 norm to K15 lag 1 among the 15 other keys. Require discrepancy <2%. K12 lag 1 scaled subtraction within 1%. Both affect 128 weights. No-op exact.",
    "mediation": "Send edited convolution output through first answer digit only vs all positions except that digit. Also prefix strictly before it vs suffix including it. Require exact tensor recombination of both splits. Record natural latitude before and after lag deletion on locked axis. Mean angle separation is paired rank 2 minus rank 1.",
    "criterion": "Order baseline >25% and positive preference at each length. Require positive lower 95% bound for lag loss and for lag minus each control, positive means per rank, template and length, and net fewer correct after lag deletion. Report cyclic permutation separately. Test whether rank angle separation decreases with lower 95% >0 and positive per length and panel. For first-site contribution, require lag gate and angle decrease, positive first-only and lag minus except_first by same signed criteria. Evaluate whether first-only exceeds except_first separately. No assumption of independent additivity. For task selectivity require <=10pp baseline gap and both adjusted effects larger on order by same signed criteria. 10000 stratified paired-list draws.",
}


def rows():
    return natural.inputs(SEED, natural.SEED, timing.wording.SEED, timing.SEED)


def contract():
    return RULES | {
        "rows": natural.digest(rows()),
        "versions": lab_plan.digest([TARGET, MATCH, SCALED]),
    }
