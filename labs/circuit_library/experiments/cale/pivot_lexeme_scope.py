"""Secondary contrasts for 400, fixed after launch but before any terminal outputs."""

from experiments.cale import lab_plan
from experiments.cale import pivot_lexeme as p

PLAN = {
    "parent": p.spec()["plan"],
    "timing": "Supplement to 400, after 399 analysis and 400 job launch. Freeze before layer 38 and before reading any 400 answers. Same subjects, no additional independent sample. Keep the primary decision unchanged.",
    "question": "Does the change from Reply to Answer regulate gain for both question positions and both list endings? Does it affect the answer computation selectively when asking for the changed position?",
    "units": "Analyze JB and JD separately. For each verb and cue keep J and partner separate but paired on the original 96 stems. Dose checks for each ending and all 400 eligibility gates. All interventions and original and strict results come from 400.",
    "effects": "For each cue and ending test (a) natural gain gap increase and (b) signed axis gain transfer vs zero and vs each orthogonal control in both directions. Also test signed transfer on clean requested lead and clean minus head-swapped J-minus-partner scores (reverse the letter contrast on the partner), using the same controls. Transfer is oriented toward Answer throughout. Count 1+3*2*3=19 tests per cue and ending.",
    "specificity": "For natural gain and for each direction of axis gain test paired equivalence within +/-0.03 across endings separately for each cue, and across cues separately for each ending (24 tests per verb and panel). For each behavior effect, transfer direction and ending, test last minus first for the same three contrasts (24 tests per verb and panel). The gain result can generalize across this small set only if all component tests pass, with equivalence evaluated separately. Do not infer specificity from a single success, nor equality from failed superiority.",
    "family": "2 panels x 2 verbs x (4 x 19 + 24 + 24) = 496 additional one-sided tests. Together with 904 primary comparisons below 4096. Reuse exact seeds, 4 strata, 1.2M draws and threshold .025/4096. Preserve every failure. No further site selection.",
}
DIGEST = lab_plan.digest(PLAN)
