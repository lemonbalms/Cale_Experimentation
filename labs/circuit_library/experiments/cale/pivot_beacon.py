"""Probe a predicted reader direction in the learned B and D vocabulary rows."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_iris as prev

ROOT, PRIOR, PANELS, FRAMES = prev.ROOT, prev.PRIOR, prev.PANELS, prev.FRAMES
NATIVE = prev.NATIVE
FAMILY = 2048
HEAD = "29e3b6d241da0cd074b18016b0c054d12c3621df73c74e9611aad0e5e284e5d5"
CONTROLS = ()
TARGETS = ("erase", "invert")
MODES = (
    "original",
    *(k + s for k in TARGETS for s in ("", "_plus", "_minus")),
    "swap",
    "restore",
)
STATES = (NATIVE, "core.7")


def arm(mode, state):
    return state if mode == "original" else mode + "." + state


ARMS = tuple(arm(k, v) for k in MODES for v in STATES)
PLAN = {
    "version": 420,
    "arms": ARMS,
    "family": FAMILY,
    "prior": PRIOR,
    "head": HEAD,
    "calibration": prev.prev.CALIBRATION,
    "question": "Does the learned B-D vocabulary contrast read the 38/63 core bypass? Is it a general letter reader? Same sample and native and clamped 0+2 mixer outputs as 419.",
    "parameter": "Use the normalized sum of individually normalized stream 0 and stream 2 BD contrasts estimated only from 414. Project half of W_B-W_D on this axis. Erase the projection from opposite rows with opposite signs or reflect it (twice as far). Never change the input embeddings. Positive control swaps B and D rows. Save the two original BF16 rows separately and restore from disk before scoring both inputs again. All groups scored with complete vocabulary. Unedited alphabet rows must match exactly.",
    "controls": "At each dose perturb exactly those two rows along the two opposite 90-degree rotations by adjacent coordinate pairs. Check realized flattened parameter distance and absolute cosine within .05 of equal and orthogonal. Test all arms even on mismatch but withhold conclusions. No control at the level of realized logit displacement.",
    "orientation": "On BD orient all B-D gaps by recipient ending and on JE/AC by the shared first letter B or D. For each edit compute reduction in the native gap at both cues, recovery of the post-transfer gap on last, attenuation of the native-minus-transfer response on last and last minus first. Test each change above one logit and over both corresponding rotation changes. Use exact signs on paired differences, not a test of their mean. Also test losses of actual clean correct at both cues, suppression of T on last, and recovery of last correct following transfer, each over unedited and both rotation arms. T always uses the same original clean correctness. Record ties and all other outcomes.",
    "gates": "Eligible as 418. Use exact one-sided paired signs at .025/2048, with positive net sign count in all four 24-pair blocks. Each wording and endpoint tested separately. Require all eight for a panel. 24*2*(5+4)*3=1296 tests. BD reader of transferred score requires controlled attenuation on last and last-minus-first and 419 direct pass. Answer mediation additionally requires T suppression and recovery of correct. Report clean retention >=.95 at both cues separately and assess clean B/D gap loss and correctness loss at first on JE and AC even if transfer did not pass. A similar disruption for first-letter B/D supports general readout. No claims of task storage or specificity from negative controls.",
}
pairs = prev.pairs


@lru_cache(maxsize=1)
def spec():
    past = prev.spec()
    return {
        "plan": lab_plan.digest(PLAN),
        "prior": past,
        "index": past["index"],
        "pairs": past["pairs"],
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
