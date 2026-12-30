"""Independent replication and within-pair composition of the selected input."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_cube as prev
from experiments.cale.causal_stats import check

ROOT = prev.ROOT
PANELS, FRAMES = prev.PANELS, prev.FRAMES
PRIOR = "8eb61143707a597770460b4e4b4b56195ac3005c29757de41d3211e789c1a55b"
SITE = "head"
BIT = 1 << prev.SITES.index(SITE)
SEED = 283417
EDITS = ("center", "difference", "length", "direction", "positive", "negative")
FAMILY = 4096
PLAN = {
    "prior": PRIOR,
    "site": SITE,
    "seed": SEED,
    "edits": EDITS,
    "family": FAMILY,
    "sample": "Independent 192 lists and their pairs. Same single-token wording cross and first vs last request as 401. No row reuse. Confirm the selected site without reselection. Repeat every one of the 64 interventions, aligned recipient and peer, and both rotated head controls, including all 401 tests. Compare all singleton effects and complete allocation. Never use partner wins as additional independent stems.",
    "composition": "Exchange only the 128 coordinates of head 5 before the output projection, also on the matched peer substitution. Treat the chosen inputs of the two list endings as a pair of vectors, and the same two inputs under the other wording as donors. Decompose each pair into its mean and a signed half-difference. Move one without moving the other. Keep the original mean and exchange the length or direction of the half-difference alone. For zero-length cases keep the original component and report the count. Require exact reconstruction with both donor parts restored and native reversal. Measure cosine and actual displacement after BF16 rounding. Compare the full site transfer with positive and negative orthogonal rotations of the single-list donor displacement (aggregate RMS ratio and absolute cosine errors <=.05 in every frame).",
    "gates": "In each direction orient Reply minus Answer on J-ending subjects. Compare loss in J minus peer, requested lead loss, requested clean lead and last minus first J loss. Each direction and endpoint test both signs of (1) whole vs zero, (2) each of four partial transfers vs zero, (3) whole vs each rotation, (4) difference vs center, (5) length vs direction. Test equivalence of whole vs each of center and difference, and difference vs each of length and direction using +/-0.05 logits. Paired strict clean and peer wins for each partial vs its native reference, both signs. For each possible part require positive oriented contribution, superiority over the competing part, and equivalence to its parent in both directions, separately for each endpoint. The paired component split is not a norm-matched ablation. No geometric claim from the answer alone.",
    "decision": "Keep the 401 primary rule for consistency including specificity. Require both control directions at the selected site for both primary J loss and last minus first, and eligibility and dose, in all four cells. Report failures. A negative or absent answer effect is not a proof of dispensability. Apply 401 tests at .025/4096, 4 strata and 1.2M bootstrap draws with two seeds and paired exact strict wins. Include the new comparisons in this same budget.",
    "implementation": "For layers 0 to 37 optimize only equal expert inputs after checking all activations, top-8 IDs and weights. On disagreement revert to full grid. Rotate packing independently. Per layer compare at least one complete batch and its permutation to full outputs and check a full sequence in every other folded call, or use full computation. Preserve layer 38 and 39 reference grid checks, native permutation and restoration.",
}


@lru_cache(maxsize=1)
def pairs():
    seen, full = prev.history()
    for x, y in prev.pairs():
        seen.add(frozenset(x[:-1]))
        full.update(map(frozenset, (x, y)))
    check((len(seen), len(full)) == (25024, 4032), "history")
    return prev.prev.prev.fresh(SEED, seen, full)


def spec():
    return {
        "plan": lab_plan.digest(PLAN),
        "index": prev.spec()["index"],
        "prior": prev.spec(),
        "pairs": lab_plan.digest(pairs()),
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
