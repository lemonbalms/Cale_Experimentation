"""308/309. Match actual gated writes in original and induced contexts."""

import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_state as p

GROUPS = ("308", "309")
SEEDS = (281239, 281251)
PAST = p.PAST + p.Study().panels()
FAMILY = 512
BASE = {"induced": "first", "native": "clean"}
DEST = {"three": (-3,), "two": (-2,), "both": (-3, -2)}
EDITS = ("actual", "moved", "rotate")
NAMES = tuple(f"{k}.{d}.{e}" for k in BASE for d in DEST for e in EDITS)
ARMS = p.layout((*NAMES, "native.restore"))
I = {tag: j for j, tag in enumerate(ARMS)}
REPLAYS = (("undo", "clean"), ("native.restore", "clean"))


def plan():
    return {
        "key": "norm",
        "parent": lab_plan.digest(p.plan()),
        "seeds": SEEDS,
        "groups": GROUPS,
        "samples": p.p.timing.f.generate(SEEDS, PAST),
        "layers": p.LINEAR,
        "arms": ARMS,
        "replays": REPLAYS,
        "contexts": BASE,
        "sites": DEST,
        "design": "Reapply the -3 prefilter V difference between paired and first to the first-only context or between the opposite and actual instructions to clean, with no early edits in the latter. Pass only the resulting postfilter V changes at -3, -2 or both. Only replace the final attention output on 6 layers. Preserve the current final input, all other states and all fixed references. Keep a native replay with change and repair.",
        "matched": "Move the prefilter change to -4 instead. At each selected destination scale its postfilter delta on each item, layer and side to match the actual immediate state-write Frobenius norm. Also rotate actual postfilter delta 90 degrees in coordinate pairs with alternating sign across heads. Use original beta and normalized key at that destination, then check actual BF16 dose within 3 percent for both controls and absolute cosine below .03 for rotations. No per-answer selection.",
        "mechanism": "Predict each actual change of final pre-gate recurrent output at fixed inputs from the two value differences, local normalized keys, beta and final query. Propagate the final query backward through the later decay and rank-one updates. Compare with actual changes from independent reruns and a baseline ignoring later decay and erasure. A predictive claim requires relative RMS error at most .10, smaller than the baseline, separately on every panel, template, destination, instruction and context. Aggregate over lists and 6 layers within each cell. This comparison concerns local recurrence, not vocabulary decisions.",
        "repair": "Rerun every experimental lane with its changes removed and require the unmodified scan and local module output. Measure local damage vs edited on each actual lane before accepting any downstream state. Reassemble the native replay input after perturbing both destinations. Require exact per-layer clean state and logit restoration, nonzero local change at some layer on every item and no collateral writes.",
        "tests": "Per wording, side and metric use four source tests from 306. For three masks require induced gain over first and separately over the stronger of the two controls per item. On native require loss of original and gain of opposite each vs clean and its own worse control. For each inner write compare both to the other write alone by subtraction for each of those 3 metrics. 28 contrasts times 8 per panel, .025/512 one-sided, exact discrete, two 1.2M stratified draws and four positive strata. Both native gates required. Induced also needs source. Require passing dose and damage for each claim. Report native damage and direction separately. A selective individual contribution requires both its isolated tests and loss on removal from both. No conclusion of equivalence from failed tests.",
    }


class Study(p.Study):
    I = I
    ARMS = ARMS

    def __init__(self):
        super().__init__()
        self.PLAN = plan()
        self.key = self.PLAN["key"]
        self.GROUPS = GROUPS
        self.REPLAYS = REPLAYS


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        _, meta = Study().prepare(preflight.check_tokenizer(Path(sys.argv[1])))
    print(json.dumps(meta, indent=2, ensure_ascii=False))
