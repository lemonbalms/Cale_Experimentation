"""Independent replication and path-specific interventions before gated normalization."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_arrow as prev

ROOT = prev.ROOT
SEED = 284359
PRIOR = prev.PRIOR
AXES = prev.AXES
PANELS, FRAMES = prev.PANELS, prev.FRAMES
SOURCES = ("core", "gate")
EDITS = (
    "move",
    "turn_plus",
    "turn_minus",
    "axis",
    "rest",
    "plus",
    "minus",
    "back_plus",
    "back_minus",
)
ARMS = prev.ARMS + tuple(s + "." + k for s in SOURCES for k in EDITS)
FAMILY = 8192
PLAN = {
    "replication": prev.PLAN,
    "seed": SEED,
    "arms": ARMS,
    "family": FAMILY,
    "design": "Freeze before observing 407. Use 288 further disjoint stems. Repeat 407 on the same frozen directions and doses and with the same coverage gates. Use the more conservative .025/8192 budget for all tests in this experiment. Study 407 has its own .025/4096 family.",
    "path": "At the final position of layer 38 head 5 exchange only the core attention output or only the gate preactivation at the two inputs to the live gated RMS norm. Compare each to both signed rotations of the same native input change. Swapping both must reproduce the entire peer head. Check exact containment in the chosen head and position. Verify full clamp, reopen, and native restoration. Re-execute 38 and 39 including expert routing.",
    "mediator": "On each separate input exchange measure the resulting head vector y. At the output projection input transmit x+P(y-x) alone, or prevent just this change by sending y-P(y-x), where x is native. Test both signed rotations of the realized change in each background. Edits at either stage use 407 geometry and dose gates by worker and aligned recipient. Store squared length, signed scalar, rounding errors and realized controls. Compare core versus gate displacements along u, maintaining orientation toward the other ending on BD. No direction fit.",
    "tests": "Apply the 407 split contrasts separately to both upstream interventions on last and last-minus-first and top-rival lead on last, using move for whole. Require move positive and larger than both input turns. Additionally test each source as dominant using move and its axis component versus the other source, both strictly larger, on both last and last-minus-first. Test both signs of combined swap loss minus core and gate losses summed. Require the axis effect to exceed JE and AC separately on both primary metrics for specificity. Test signed scalar relative to zero and the other source in both directions for BD last and last-minus-first. B recipient negates u dot (y-x), D recipient keeps sign. Exact paired sign tests in both directions vs native on all edits. Distinguish per-source delivery, controlled mediation, relative and absolute recovery, dominance and selective effects. All eight BD cells are needed for any BD-wide conclusion. No inference about other tasks or necessity for top-1.",
}


@lru_cache(maxsize=1)
def pairs():
    return prev.generate(SEED, (prev,))


def spec():
    prior = prev.spec()
    return {
        "plan": lab_plan.digest(PLAN),
        "index": prior["index"],
        "prior": prior,
        "pairs": lab_plan.digest(pairs()),
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
