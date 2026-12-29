"""Retrospective comparison on the recorded two-way exchanges in 206 and 207."""

import json

from experiments.cale import lab_plan, preflight
from experiments.cale import match_plan as p

CONTROL = ("edit.n0", "edit.n1", "other")
ORDER = ("none", "L", "D", "LD", "R", "LR", "DR", "LDR")
PLAN = {
    "timing": "Exploration after 206/207 primary and composition results and the 208 four-corner asymmetry. Written before inspecting the new eight-cell results. No independent confirmation and no change to any existing decision. The 209 run lacks a digit-only arm.",
    "audit": lab_plan.digest(preflight.read(p.ROOT / "match-audit.json")),
    "originals": lab_plan.digest(preflight.read(p.ROOT / "match-native.json")),
    "inputs": {str(k): v for k, v in p.SIGNED.items()},
    "donor": "letter only. Pair even i with i XOR 1 in the same batch. Hold numbers, text of the question, order of options and distractor labels fixed. Use canonical AB or CD as the starting point. Always identify the slot from prompt_gold and options, never the field slot which refers to the last number even for first-number queries.",
    "order": list(ORDER),
    "cells": "L = two tag tokens, D = four digit positions at those same options, R = all remaining states. At the output of layer index 23 use original i, tag i, digits i, both i, both peer, digits peer, tag peer, original peer. Check disjoint union of sites, natural pair and all three replay digests and exact logit restoration. Only live is a literal batched exchange. Fixed is a sensitivity check with a later restriction, as are both prefix locks.",
    "focus": "First printed slot A to B. Repeat descriptively in B to A (slot 1), C to D and D to C. Each cohort and slot contains 96 lists times 4 pairs. Retain native errors, distractors and ties; show all eight winners, their joint histograms, each single omission from the full donor and minimal sufficient subsets.",
    "question": "If L plus all remaining positions was needed to switch the answer, which part matters? In pairs choosing c,c,c,b at 0,L,DR,LDR, count whether adding D to L or adding R to L suffices (both, D only, R only, neither, ambiguous). Count exact LD, LR and LDR conjunction patterns on all pairs. These are operational winner patterns, not Boolean units.",
    "score": "m is the canonical minus alternate logit. Split the observed total mL+mDR-m0-mLDR into L by D and L by R contrasts. Evaluate each with the third factor absent and present. Report both paths and their symmetric average. Require exact algebraic reconstruction. Also test whether restoring D alone at the full donor changes the answer toward c and increases m relative to two norm-matched rotations and the other positions. Repeat for L. No isolated matched R intervention exists.",
    "path": "For single omissions at LDR, score whether c is recovered after replacing that site set from the canonical sibling, keep gives c and block restores b on the same pair. Compare to substituting each edit rotation or other-site edit, each keep rotation, each block rotation and near. Require exact rescue and revert. This is a path test on omissions, never an eight-cell factorial at layer 24.",
    "statistics": "Each original list contributes four pairs per slot, no filtering. Show estimates, four 24-list panel means and one-sided lower bounds at 0.025/1024 from the original paired 100000 stratified draws. Directional support requires positive mean in every panel and positive lower bound in 206 and 207 in live and fixed. For an omission require >0.5 response and route frequencies and positive matched differences in both choice and margin for edit, same-pair frequency for route. Report both directions of the difference between symmetric D and R contributions. Keep exploratory even when all controls pass.",
    "limits": "The same digits remain printed; the states at digit positions can carry information about earlier tokens. Rest includes downstream tokens and batch effects. The estimated split depends on the intervention and the chosen decomposition. No claim for weights, unbatched prompts, new data or a unique circuit.",
}
if __name__ == "__main__":
    print(json.dumps(PLAN, indent=2, allow_nan=False))
