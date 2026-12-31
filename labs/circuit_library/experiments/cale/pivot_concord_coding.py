"""Independent natural-state question × layout contrasts, frozen before readout."""

from experiments.cale import lab_plan
from experiments.cale import pivot_concord as p

KEYS = ("seven", "six", "joint", "near", "far")
TESTS = ("direction", "aboveFoil", "exact", "layout", "question", "gain", "sameSign")
TAILS = 2 * 3 * 2 * len(KEYS) * len(TESTS) * 2
PLAN = {
    "study": 679,
    "prior": lab_plan.digest(p.PLAN),
    "keys": KEYS,
    "tests": TESTS,
    "tails": TAILS,
    "679": "Use all natural post-gate heads from study 673 before edits. No fitting. Center 26 uppercase vocabulary rows, multiply by the corresponding output columns, project the unedited head states in float64. Analyze 7, 6, their sum and high/low principal bands of 7. No residual gains, norm, later layers or activation labels used by the projection. Verify decomposition of head 7 with middle axis and reconstruction of four natural states.",
    "680": "For each stem, frame and panel order by layout then question. D=(00-01-10+11)/4. L=(00+01-10-11)/4. Q=(00-01+10-11)/4. Reversed-end primary and transfer: expect D favors the initial first over last letter, exceeds foil (first minus last middle letter) and ranks those endpoints strict maximum and minimum among all 26 on a majority of items. In BB/XX assess same B versus X for D as a negative control, expect positive L instead. Test signed L and Q separately on the same axis. Ignore absolute signed ranks of natural effects as a claim of causal use.",
    "681": "Compare D on the same two letters with the actual reduction of the native target-rival gap after the corresponding state edit (seven=cut, six=sixOff, joint=bothOff, near=near, far=far) at the final live logits. Average the four gap losses with target always correct for each of the four prompts. In BB/XX use L as the predictor. Test positive loss and sign agreement greater than half with zero treated as no credit. Report centered correlation with a paired quarter rotation (shift by 24 stems) as descriptive comparison. Require both predictions across both frames and blocks separately for evidence of a relationship. This compares a local predictor to a measured intervention, without asserting isolated mediation by D.",
    "rules": "Preserve all 96 stems per block. Both cues and placements must meet 673 eligibility. Same quarter, mean, two directions, exact sign threshold and family as 673. Require all four cells per unequal panel separately. Bootstrap 10000 resamples of entire stems by block. Use the same items as 673, not another replication.",
}
assert TAILS + p.TAILS <= p.FAMILY
