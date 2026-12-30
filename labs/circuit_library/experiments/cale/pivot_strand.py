"""Confirm transfer to the opposite ending and isolate four residual streams."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_weave as prev

ROOT, PRIOR = prev.ROOT, prev.PRIOR
PANELS, FRAMES = prev.PANELS, prev.FRAMES
SEED, FAMILY = 285401, 8192
SINGLES = (1, 2, 4, 8)
NATIVE = "native.clean"
FULL = "15"
SENSES = ("plus", "minus")
CONTROLS = (FULL, *map(str, SINGLES), *("back" + str(k) for k in SINGLES))
ARMS = (
    NATIVE,
    *map(str, range(1, 16)),
    *(k + "." + s for k in CONTROLS for s in SENSES),
)
PROBES = {str(k): (str(k), str(15 ^ k), "back" + str(k)) for k in SINGLES}
GATES = {
    "response": "Within each 96-stem endpoint, T means originally strictly correct then the other ending wins strictly across the entire vocabulary. Use all 96, ties count as neither. Test last T above both rotations, zero (no edit), and first T. Require loss of actual correct on last and first correct retained on at least 95% of originally correct first questions. The last condition is a descriptive safeguard. Pair within stem, keep each verb, wording and endpoint separate.",
    "rescue": "For each candidate test forward T above zero, both rotations about original and first T, and loss of correct. Also require full T above complement T, both rotations starting at full above complement T and actual correct restored above full. All comparisons use last except explicit first control. Report changes in correct and T at first for every arm.",
    "gate": "Every claim requires the full swap gate in the same cell, native eligibility as 412 on both cues, both wordings per verb and both endings, and matched plus/minus controls on those frames for that site. At fixed worker, aligned endpoint and frame, require absolute cosine and fractional length error <=.05 for pooled realized vectors after casting. Report individual failures. Require all 8 cells per panel. Paired exact one-sided sign tails strictly below .025/family and a positive mean in each of four ordered 24-stem blocks. No pooling correlated wordings or endpoints for inference. Report signed ending logit gaps and original versus best rival margins descriptively.",
    "extra": "Both signs for paired change of correct and of T vs no edit at both cues in every non-native arm. These include duplicates of some primary tests counted again. No equivalence inference from a failed test.",
}
PLAN = {
    "version": 414,
    "seed": SEED,
    "prior": PRIOR,
    "panels": PANELS,
    "frames": FRAMES,
    "arms": ARMS,
    "family": FAMILY,
    **GATES,
    "swap": "Confirm the exploratory 412 transfer on disjoint lists. Test whether swapping a single one of four contiguous 2048-wide residual streams at 38/63 before adding the unchanged attention write suffices and whether restoring it brings back correct predictions. Compare all 16 bit masks and both signs of within-stream orthogonal turns about native for each single and full. Also turn around the full exchange for each single restoration. Roll and restore through layer 39, maintain all heads, gains and prefixes at recipient values.",
    "allocation": "Report order-averaged contributions across 24 permutations to T and last margin loss, plus counts for every subset. No ranking test. For a separate study, preserve only 32-pair sums of native residual differences per worker in copy Reply last by panel, oriented as printed. No use of output predictions for direction fitting.",
    "budget": "24 endpoints x (5 full + 4 x 9 single and restoration + 8 x 33 secondary) = 7320 tests. Success of one stream requires both directions of intervention. Failure cannot exclude distributed or redundant information.",
}


def generate(seed, extra=()):
    a = prev.prev.prev
    return a.source.generate(
        seed, (a.source, a.prev.prev, a.prev, a, prev.prev, prev, *extra)
    )


@lru_cache(maxsize=1)
def pairs():
    return generate(SEED)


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
