"""Freeze an asymmetric, two-direction alternative to the primary input mediation test."""

import json

from experiments.cale import corners_plan, lab_plan, lexical_plan

PLAN = {
    "timing": "Secondary analysis after 208 crossover and the retrospective split of 206 and 207, while 209 runs. No 209 intervention score read. No input-table intervention scores available. Does not change lexical or corners decisions.",
    "input": lab_plan.digest(lexical_plan.RULES),
    "pattern": lab_plan.digest(corners_plan.PLAN),
    "scope": "Only the first two physical slots of the same 208 and 209 lists. Separate predictions for the first slot and the second slot as an extension. All 384 pairs per slot and cohort. Not new prompts for the 208 effect.",
    "question": "Can an edit of ordinary token rows alone generate the joint requirement observed after both sets of input rows changed naturally, with either reading of the ngram rows? The primary lexical path test instead expects transfer by the two label states alone in both directions.",
    "identity": "On canonical AB i and BA j=i XOR 1, natural AB equals joint j and natural BA equals joint i. Token i equals ngram j, token j equals ngram i at the level of the expected inputs. Check all four output scores, not just winners. Do not merge runs. Refuse a shared interpretation if there is any output mismatch on these pairs. Require the original lexical undo, revert and rescue equality checks.",
    "squares": "Hold ngram input fixed at AB. In order 00,10,01,11 use base, keep, block, token from i. Holding ngram fixed at BA use token, block, keep, base from j. In each square, bits denote the source of the two label positions at output 23 and its complement respectively. These are paired interventions within a batch, not independent examples.",
    "pattern_test": "Starting letter c=A for slot 0, c=B for slot 1, b=the other. For each ngram background require choices c,c,c,b, separately and on the very same pairs. Require joint rate above .9 for slot 0 and .5 for slot 1, higher than replacing either middle cell alone by either corresponding norm-matched control on the same background. Require positive m10-m11 and m01-m11 on each background and positive interaction m10+m01-m00-m11 separately, with m=score c minus score b. Test interaction specificity against the same four one-cell replacements per background, separately from winner tests. Preserve failures.",
    "overlap": "Also require the same-pair pattern on both backgrounds AND the aligned-left natural crossover in live and fixed to exceed the slot threshold. Treat this as a bridge only when the corresponding corners pattern passed 209 and both sets of exact score checks pass. No pooling across slots. Report primary lexical input and route separately and never upgrade a failed primary.",
    "inference": "Four 24-list panel means and paired 100000 stratified list bootstrap lower bound at 0.025/1024 must all exceed zero for every required comparison in both 208 and 209. Use 209 only for the parent corners confirmation. No claim that a particular updated row stores the algorithm, that ngram information is unnecessary in general, or that the remaining states are localized.",
}
if __name__ == "__main__":
    print(json.dumps(PLAN, indent=2, allow_nan=False))
