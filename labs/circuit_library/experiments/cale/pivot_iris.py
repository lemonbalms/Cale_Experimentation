"""Intervene on the raw state, group scale and sigmoid in the final mixer."""

import json
from functools import lru_cache

from experiments.cale import lab_plan, pivot_mixer
from experiments.cale import pivot_ribbon as prev

ROOT, PRIOR, PANELS, FRAMES = prev.ROOT, prev.PRIOR, prev.PANELS, prev.FRAMES
NATIVE = prev.NATIVE
FAMILY = 4096
SOURCES = ("core", "core.plus", "core.minus")
CONTROLS = ()
BITS = (1, 2, 4)


def arm(k, m):
    return f"{k}.{m}" if m else NATIVE


ARMS = (NATIVE, *(arm(k, m) for k in SOURCES for m in range(1, 8)))
PLAN = {
    "version": 419,
    "arms": ARMS,
    "weights": pivot_mixer.WEIGHTS,
    "prior": PRIOR,
    "family": FAMILY,
    "question": "Does transfer via the restricted 0+2 direction in 418 reach the final mixer with the later three writes fixed? Which part of the final readout changes the choice? Same subjects, no replication credit.",
    "edits": "Hold MLP38, attention39 and MLP39 injected products at native values, retain only the changed bypass. Cross 1 raw four-stream state, 2 inverse group RMS, 4 sigmoid mixing weights of each edited state with native, retaining learned normalization weights. Reconstruct all eight corners on the core and both forward rotations, require exact native and all-open mixer identities and unchanged prefixes. Compare only on eligible cells gated by 418 core transfer.",
    "tests": "Per non-empty mask on last questions test T over native, first T and both rotations and correct loss versus native. Require >=95% first retention as in 418. For each bit additionally test both directions of paired T and C comparing 7 to the mask missing that bit. A contributing bit requires gate 7, positive controlled singleton and drop with correct recovery. Evaluate exact paired one-sided signs with four positive 24-stem sums at .025/4096, all eight endpoints per panel. 24*(7*5+3*4)=1128. Report order-averaged allocations of transfer and logit loss. Controls are matched at the 38 input, not at each downstream product.",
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
