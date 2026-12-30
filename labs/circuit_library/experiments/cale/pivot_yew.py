"""Preregister out-of-sample projection, full-vocabulary addition and readout tests."""

import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_fir_capacity as capacity
from experiments.cale import pivot_pine as old
from experiments.cale.causal_stats import check

ROOT, PRIOR, FRAMES = old.ROOT, old.PRIOR, old.FRAMES
NATIVE, FULL = old.NATIVE, old.FULL
ARMS = (NATIVE, FULL)
PANELS = ("first96", "next96", "last96")
SENSES, BRANCHES, CONTEXTS = old.SENSES, old.BRANCHES, old.CONTEXTS
DOSES = ("axis", "fixed")
MIXERS = ("frozen", "rms", "gate", "native")
SEED = 296801
FAMILY = 16384
STEP = 36
PLAN = {
    "index": 481,
    "seed": SEED,
    "family": FAMILY,
    "step": STEP,
    "panels": PANELS,
    "frames": FRAMES,
    "branches": BRANCHES,
    "contexts": CONTEXTS,
    "doses": DOSES,
    "mixers": MIXERS,
    "481": "Use the first 288 of the 979 available pairs from the previous capacity draw, randomizing endpoint order only. Three separate 96-list panels, all fresh relative to 477. Same eight prompts, last position, AC unit vector in streams 0 and 2, frozen host attention with gain at 39. Insert the peer coordinate or apply fixed +36 to C and -36 to A without reading the peer state. Compare the direct sum, recomputed MLP and both. Re-index peer insertion for recovery, checking the real peer endpoint. Score the original target. Never pool mirrored endpoints as independent samples.",
    "482": "Record two 90-degree rotations of realized movement at the input and two at each final hidden state. Require relative transfer error <=.05 and both rotation length error and absolute cosine <=.05 for every worker and ending. Native eligibility as in 477. Match all native scores, permutation, undo, matrices and token hashes. Per target, dose, branch, last or first, metric (strict wins and correct margin) and direction require insertion loss and restoration gain against zero and the four absolute controls in all four wordings and all three panels. First-letter changes are side effects. Report each failure including ties, reversals, newly correct and newly lost cases.",
    "483": "Before top-k, compute additive logits for every token as sum-only + MLP-only - original using float32 on native BF16 outputs. Compare simultaneous minus additive and simultaneous minus each solo path, signed, vs zero, subject to all three branch gates. Require all wordings and panels separately for a stable sign. Also count rescues among actual induced losses with neither branch alone sufficient, partitioned by whether additive wins. Keep additive-only successes. Repeat additive and real readouts with native RMS and gate held at host values, freeing each separately and both, with exact native reconstruction. Descriptive decompositions use target versus opposite letter logits and full rankings separately. Nonadditivity of the final score does not imply a logical gate.",
    "484": "Descriptive within-wording matched recovery: restrict to unmodified strict wins lost to a strict win of the opposite endpoint. Compare C and A by equal total weight per ending within each floor bin of the initial deficit (1 logit) and absolute displacement (2 units). Use minimum of the two counts per bin as its common weight. Fixed dose uses only deficit bins because magnitude is constant. Report overlap, within-bin imbalance and gaps. Flag fewer than 16 matched equivalents per wording. Never pool as independent replications. Bootstrap interval estimates use 10000 resamples of lists with their four wordings intact.",
    "tests": "13824 one-sided sign tests. Ties do not vote. Each p < .025/16384 with net positive signs in each fixed block of 24. 24 frames x 2 endings x 2 doses x 2 directions x 2 metrics x 2 signs x (3 paths x 5 comparisons + 3 joint contrasts). A minimum of 20 favorable signs in the absence of opposition. No crossover between groups to salvage a failure.",
}


@lru_cache(maxsize=1)
def pairs():
    sample = list(capacity.candidates())
    check(len(sample) == 979, "capacity")
    rng = random.Random(SEED)
    return [rng.sample(pair, 2) for pair in sample[:288]]


@lru_cache(maxsize=1)
def spec():
    ref = old.spec()
    check(
        ref == json.loads((ROOT / "pivot-pine-inputs.json").read_bytes()),
        "previous inputs",
    )
    return {
        "index": ref["index"],
        "block": 0,
        "previous": lab_plan.digest(ref),
        "pairs": lab_plan.digest(pairs()),
        "plan": lab_plan.digest(PLAN),
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
