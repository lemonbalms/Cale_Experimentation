"""Path test on the same quill prompts. Frozen before reading any native scores."""

from experiments.cale import lab_plan
from experiments.cale import pivot_quill_edit as edit

p = edit.p
ARMS = (
    "clean",
    "columns",
    "matched",
    "equal",
    "parallel",
    "cross",
    "rest",
    "other",
    "restore",
)
PLAN = {
    "prior": lab_plan.digest(edit.PLAN),
    "arms": ARMS,
    "timing": "Same prompts as the column tests. Secondary prediction fixed while capturing states, before inspecting channel selection or answers.",
    "path": "Using the same actual 16-column knockout at the last token, measure the removed vector and its projection onto the three calibration axes. Restore just those coordinates to the knockout. Compare to adding back an equal length on the unrelated alphabet's subspace. For the converse, restore the orthogonal complement, leaving just the three coordinates missing. Compare to erasing an equal length in that unrelated direction from the original. Also match the output movement of the norm-matched column control to the full knockout.",
    "dose": "Match BF16 displacements individually by 20 scalar bisections as in 378. Include all rows. Gate each comparison separately if any paired movement differs by more than 3 percent. Keep the original 3 percent weight size gate for the whole-column comparison. Retain failed outcomes and the first cue descriptively.",
    "criteria": "Both last-letter relative score and requested gap. Full removal worse than output-matched control. Adding back only parallel beats knockout and dose-matched unrelated repair. Removing only parallel worse than clean and equal unrelated removal. Require native eligibility for this frame, the main columns result for the same group, both positive stratified lower bounds and all four blocks. Replicate on the two panels and two instructions in both alphabets. No fraction interpreted as mediation percentage.",
    "budget": "432 previous + 8 groups x 10 paired comparisons = 512. These use the same test stems, not a further replication.",
}
