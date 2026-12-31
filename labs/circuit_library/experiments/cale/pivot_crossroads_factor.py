"""Supplementary factorial test registered while the 713 suffix is still running."""

from experiments.cale import lab_plan
from experiments.cale import pivot_crossroads as p

PLAN = {
    "parent": lab_plan.digest(p.PLAN),
    "718": "Four cells: native N, source L, all changed layer-35 attention head outputs H in N (pre-output projection), L with those same head outputs reset R. Use ALL 16 heads. 706 is historical. Confirm on independent 713 at both origins. For the unequal panels and fixed near and far logits, evaluate additive prediction P = H + R - N of L. Require it to beat H alone AND R alone in summed squared error on L and leave <10% of squared movement from N. Also test residual >10% as a separate alternative. One-sided exact nonzero sign over 192 stem sums, both 96-stem mean contrasts positive and p<.025/4096 per test, every context and metric, same eligibility. Label origin separately. No equality or exclusivity claims. Each source has 16 tests. Keep original tests and thresholds unchanged.",
    "719": "For unambiguous exact reciprocal exchanges, track target vs the same original wrong winner across all four cells in both directions. Historical 706 only if this winner is the fixed near letter. 713 both all such winners and near subset. Classify pairs with a strict swap predicted by H, R, both, neither, and additive prediction. Identify pairs needing a nonzero interaction to cross strictly (additive margin on wrong side or tied in either direction). Separately classify additive overshoots, ties and the contribution opposing the change. Do not equate the two-candidate diagnostic to the full vocabulary. Sparse counts only. No re-selection of samples.",
}
