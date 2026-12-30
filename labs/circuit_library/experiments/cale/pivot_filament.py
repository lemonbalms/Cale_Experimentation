"""Predict a single residual direction per letter pair using only prior input contrasts."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_strand as prev

ROOT, PRIOR = prev.ROOT, prev.PRIOR
PANELS, FRAMES = prev.PANELS, prev.FRAMES
NATIVE, FULL, SENSES = prev.NATIVE, prev.FULL, prev.SENSES
SEED, FAMILY = 285547, 4096
PROBES = {
    "axis": ("axis", "rest", "back"),
    "constant": ("constant", "subtract", "reverse"),
}
CONTROLS = (FULL, "axis", "back", "constant", "reverse")
ARMS = (
    NATIVE,
    FULL,
    "axis",
    "rest",
    "constant",
    "subtract",
    *(k + "." + s for k in CONTROLS for s in SENSES),
)
PLAN = {
    "version": 415,
    "seed": SEED,
    "prior": PRIOR,
    "panels": PANELS,
    "frames": FRAMES,
    "family": FAMILY,
    "arms": ARMS,
    **prev.GATES,
    "hypothesis": "A fixed rank-one linear interchange reproduces directed answers on independent stems. A fixed translation may induce the answer even without using the new donor's state for the forward edit. It may also change first-letter answers, a failure of task specificity.",
    "calibration": "Before seeing the test set, sum all three 414 native residual sums per panel and divide by 96. Only copy Reply last is used. No score selection. One vector d per pair is oriented left minus right. Use d/||d|| in float64 to project peer minus recipient. In a separate arm translate by -d for the left recipient and +d for the right recipient at both cues. This second intervention is supplied the endpoint labels. Exchange only 38/63 bypass as in 414. Cast edited vectors back once, verify exact reciprocal complements.",
    "controls": "Apply both signs of within-stream perpendicular rotations of the realized change around the original and around the fully swapped residual for the reverse. Retain all failures. Report projected difference energy as sum of squared coefficients divided by total squared difference. Compare T for axis and constant both signs as a separate contrast.",
    "tests": "24 endpoints times (5 full + 2*9 primary + 15*8 secondary + 2 translation comparison) = 3480 tests. Same thresholds and question grouping as 414 except family .025/4096. No extrapolation across letter pairs since each has its own axis.",
}


@lru_cache(maxsize=1)
def pairs():
    return prev.generate(SEED, (prev,))


@lru_cache(maxsize=1)
def spec():
    past = prev.spec()
    return {
        "plan": lab_plan.digest(PLAN),
        "prior": past,
        "index": past["index"],
        "pairs": lab_plan.digest(pairs()),
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
