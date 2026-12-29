"""Specify the paired output pattern before inspecting 209 intervention scores."""

import json

from experiments.cale import lab_plan, preflight
from experiments.cale import recombine_plan as p

ARMS = (
    "edit",
    "edit.n0",
    "edit.n1",
    "other",
    "cue",
    "block",
    "block.n0",
    "block.n1",
    "near",
    "keep",
    "keep.n0",
    "keep.n1",
    "rescue",
    "revert",
)
PANELS = ("live", "fixed", "lock", "lock_fixed")
LIMITS = (0.9, 0.5)
CONTROL = ("edit.n0", "edit.n1", "other", "cue")
PLAN = {
    "timing": "Secondary hypothesis after 208 and its ordinal analysis. 209 native checks are known. 209 is running and no 209 intervention scores have been examined. No change to the parent decisions.",
    "question": "When binding a number in the first physical slot to B instead of A, is one input sufficient, are both needed, or is either sufficient? Do the four observed A/B scores depart from an additive account? Test slot 0 first and a separate extension for slot 1. No hypothesis for slots 2 and 3.",
    "frozen": {str(k): v for k, v in p.SIGNED.items()},
    "native": lab_plan.digest(preflight.read(p.ROOT / "recombine-native.json")),
    "model": preflight.REVISION,
    "sites": p.positions("left"),
    "alignment": "Within each eight, pair receiver i with i xor 1. Keep late letters, options, numbers and question constant. Even i is canonical AB. Use only aligned-left edits for the four corners. Their donor i xor 3 equals peer i xor 1 at the two early letters because the GPU source check requires exact equality before -26 under xor 2. Verify exact displacement lengths against the reverse and late flip. A cross-question edit is never a single-pair reference. No such equivalence for late labels.",
    "corners": "At the output of layer index 23 let X be positions -40 and -33 and Y the remaining state. 0 means from AB and 1 from BA. In order 00,10,01,11 take native i, edited i, edited i xor 1, native i xor 1. Four readings of the batched runs, not four independent single-example forwards. For each control keep native endpoints and replace the two mixed runs. Controls need not instantiate literal X/Y swaps.",
    "unit": "Every list contributes four pairs per slot (both endpoint questions by both other-pair orders), without filtering native errors, other letters or ties. Verify separate eight unchanged pairs per list querying the late side. Use four 24-list panels and 100000 paired list draws stratified by panel as in match_report. No claim for single-prompt unbatched execution.",
    "pattern": "Canonical letter c is A in slot 0 and B in slot 1. The other letter b is B in slot 0 and A in slot 1. Joint requirement means unique choices c,c,c,b. Report all 4^4 outcomes plus ties as a fifth possible symbol with the four logits recoverable. The label-only pattern is c,b,c,b, rest-only c,c,b,b and either c,b,b,b. Report all, also on both-correct native pairs.",
    "comparisons": "Require pattern frequency >0.90 for slot 0 (>0.50 for the separately named slot 1 extension) and higher than each matched edit rotation, other-pair and cue-only control. Require positive mean m01-m11 and m10-m11 in raw canonical margin m=logit[c]-logit[b]. Require >90% exact preservation of the late answer in all four corners when the late pair is queried. These are the pattern tests.",
    "interaction": "Separately require the mean of m10+m01-m00-m11 to be positive and exceed all four edit controls. This is the same ordinal excess as in the order study, twice the mean, resolved by slot. A nonzero signed interaction rejects additive margins on these measured pairs. The winner pattern alone does not. Also show both conditional effects and predicted m11 under additivity.",
    "path": "Within the same pairs require >0.90 (slot 1 >0.50) to have the joint pattern at edit and keep and the rest-only pattern at block. Compare this conjunction to replacing keep by each keep rotation, or block by each block rotation and near. Require exact rescue of all four logits and exact revert in both directions. This tests the effect of carrying the edited label states through index 24, not a literal gate unit.",
    "decision": "208 discovery only. In 209 require positive panel means and positive one-sided lower bounds at 0.025/1024 in both live and fixed. Report locked variants as sensitivity only. Claim nonadditivity and mediation each contingent on pattern and its own tests. The second slot cannot rescue failure of the first. Keep every failed contrast.",
    "limits": "Y includes all remaining sequence positions and there may be numerical or routing interactions within the batch. This does not localize the effect within Y, separate absolute position from letter or tokenization, or establish a Boolean implementation or knowledge storage.",
    "layouts": list(PANELS),
    "arms": list(ARMS),
    "controls": list(CONTROL),
    "thresholds": list(LIMITS),
}

if __name__ == "__main__":
    print(json.dumps(PLAN, indent=2, allow_nan=False))
