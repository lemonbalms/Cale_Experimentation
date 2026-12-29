"""Test whether the signed effect travels through L23, and where it separates."""

from experiments.cale import causal_crosscue as prior
from experiments.cale import causal_dose as sweep

NAME = "dosepath-100"
SEED = 280152
BATCH = 4
weight = prior.weight
project = prior.project
ELIGIBLE = ["even_D", "odd_R"]
PARENTS = {
    "dose-98": "bcdc8f7592d255a96f2510cfea3182abf1d34286424186f4ac2275cf82b19e0f",
    "dosecheck-99": "bfb782a1913774f5286ed40016338c588f85aa20954a7cd91e5f0ccdf50704cc",
}
LEAD = "full"
EFFECTS = (LEAD, "via", "cut", "removed")
INTERVENTIONS = (*(key + "_" + s for key in EFFECTS for s in sweep.SIGNS), "middle")
CONTROLS = tuple(a + "_" + suffix for a in INTERVENTIONS for suffix in ("a", "b"))
ARMS = ("base", "noop", *INTERVENTIONS, *CONTROLS, "recover_plus", "recover_minus")
RULES = {k: prior.RULES[k] for k in ("model", "fit", "basis")} | {
    "seed": SEED,
    "tokens": prior.fit.HASHES[SEED],
    "arms": list(ARMS),
    "parents": PARENTS,
    "claims": ELIGIBLE,
    "dose": LEAD,
    "amount": sweep.LEVELS[LEAD],
    "source": "Repeat the prespecified largest dose passing the balanced endpoint of dose-98 and dosecheck-99 independently. Preserve all 4 receiver scores and both directions, origins and endings. Only listed metrics from the chosen strength are inferential targets. No claim inferred from transfer of a different endpoint.",
    "relay": "Source at L19 list+options. At L23 transplant only induced option+tail changes (37 tokens) to clean background, clamp the same sites on the perturbed run back to clean, reinsert and verify exact state and four final logits. Every source, transfer and clamp has 257 and 911 hidden-axis rotation controls within 3% of realized per-example norm, clamps controlled from perturbed run.",
    "test": "For E_D and O_R as previously defined use balanced within-list particle averages for primary, report both origins unpooled separately. Six claims, 1-.05/6 two-sided intervals (10000 bootstrap draws within 24-list panels). All effects require both panel means and interval lower bound positive, separately for each ending and both trials. First two claims: signed component positive and above both absolute controls on source, via and source-minus-cut. Residuals also reported; do not infer exclusivity. Report R1 strict choice exchanges requiring correct/wrong swap, controls retaining own background, cut reversal and recovery on both endings and both panels.",
    "separation": "L23 clean-relative midpoint=(plus+minus)/2-clean and odd=(plus-minus)/2. Verify exact recomposition pre-rounding. Report odd-only residuals for both components descriptively. Conditional on respective route: (3) For E_D, midpoint alone on clean shifts D positively and removing it from both via arms causes E_D loss, both above absolute matched rotations applied on their own backgrounds. (4) Test whether removing that same midpoint on via significantly reduces O_R versus both absolute removal controls. Failure does not prove independence. (5-6) For each endpoint separately, both via and loss exceed half the source score. No claim of storage from activation transfer.",
}


def rows():
    return prior.fit.fresh(SEED)


def contract():
    return prior.fit.prior.screen.design.seal(rows(), RULES)
