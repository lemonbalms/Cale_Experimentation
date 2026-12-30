"""Prospective confirmation of the signed mechanism, including two product interventions."""

import json

from experiments.cale import lab_plan
from experiments.cale import pivot_corners as prev
from experiments.cale.causal_stats import check

ROOT = prev.ROOT
PANELS = prev.PANELS
EDITS = ("linear", "double", "peer")
FAMILY = prev.prev.FAMILY
PLAN = {
    "prior": prev.spec(),
    "edits": EDITS,
    "family": FAMILY,
    "panels": PANELS,
    "sample": "Only after both frozen templates pass every 390 pilot criterion. Use the entire sealed 192 pairs. No replacements. Run both cues under both wordings, changing only first vs last within each wording. Group by the 96 stems in each panel, preserving the fixed four blocks of 24. Apply the 389 clean eligibility and geometric thresholds in every cell. A claim needs all four last cells. Test J. Report partner and first cues separately.",
    "repeat": "Retain all 389 arms, both source controls, geometry, complementary heads, per-factor signed mirrors and 186. Repeat all 389 path, cue and discrete tests. Confirm both the gate and up score paths and both cue contrasts and both complement contrasts on head 5. Evaluate strict win transitions separately. Never infer complete mediation from restoring a gate.",
    "decomposition": "Repeat 390 with the same signed projection against the natural partner product. For h5 insertion expect a positive gate term, negative up term and negative linear sum. Require negative total both with and without BF16 multiplication rounding, and rounding smaller than 10 percent of the absolute negative mean signal in the sense -mean(total) > 10*mean(abs(rounding)). Test the corresponding removal of the bilinear cross term before rounding separately. Report the cross term without imposing a sign.",
    "transfer": "For h5 from each local background require the measured product, column and outgoing residual projections onto the natural product difference to be positive for gate insertion, negative for up and both insertion, and reversed in sign for repair. Require every direction to beat both upstream perpendicular controls on the same stems. Use actual 241 column and residual injection axes. No zero axis allowed. In each context require the corresponding local score effects and both cue contrasts from 389, including the joint product.",
    "new interventions": "In the clean background replace only 241 by the h5 product minus its exact interaction (linear), plus its interaction (double), or the unedited peer product. Round once to BF16. Test a negative partner-direction numerator for linear. Require improved requested lead and J-vs-partner scores from linear and decreased scores from the peer product, both raw and beyond matched mirrors with pooled absolute cosine <=.20. Require the corresponding raw and mirror-adjusted last-vs-first difference for J minus partner. Double is an exploratory dose check, with no directional requirement. Describe the score changes without attributing downstream rounding or nonlinearities to the input product.",
    "decision": "New tests and repeated tests share one .025/4096 budget. Both 1.2M stratified bootstrap lower bounds and all four 24-row means strictly positive for each directional contrast. Exact paired one-sided tests for discrete outcomes. Report the decomposition, aligned transfer, both paths with score controls, direct interventions and strict behavior separately. Confirm the full score mechanism only if every component other than discrete behavior succeeds.",
}


def layout(job):
    check(job in (0, 1, 2), "worker")
    return [
        (
            [
                x
                for pair in prev.reserve()[96 * i + job : 96 * (i + 1) : 3]
                for x in pair
            ],
            name,
        )
        for i in range(2)
        for name in prev.LABELS
    ]


def spec():
    return {
        "plan": lab_plan.digest(PLAN),
        "index": prev.spec()["index"],
        "layouts": [lab_plan.digest(layout(j)) for j in range(3)],
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
