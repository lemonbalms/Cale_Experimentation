"""Locate each causal input edge of the last two candidate value sites."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_stencil as prev

ROOT, PRIOR, AXES = prev.ROOT, prev.PRIOR, prev.AXES
PANELS, FRAMES = prev.PANELS, prev.FRAMES
SEED = 285137
FAMILY = 12288
SLOTS = (61, 63)
SINGLES = (1, 2, 4, 8)


def taps(slot, mask):
    return tuple(slot - 3 + i for i in range(4) if mask & (1 << i))


ROTATE = tuple(f"{slot}.{mask}" for slot in SLOTS for mask in (*SINGLES, 15)) + (
    "all",
    "pair",
)
CONTROLS = (*ROTATE, "axis", "back")
ARMS = (
    "native.clean",
    "native.swap",
    "all",
    "pair.only",
    "pair.omit",
    *(f"{slot}.{mask}" for slot in SLOTS for mask in range(1, 16)),
    *(k + "." + sense for k in ROTATE for sense in ("plus", "minus")),
    "axis",
    "rest",
    "plus",
    "minus",
    "back_plus",
    "back_minus",
)
PLAN = {
    "version": 411,
    "seed": SEED,
    "prior": PRIOR,
    "axes": AXES,
    "panels": PANELS,
    "frames": FRAMES,
    "slots": SLOTS,
    "arms": ARMS,
    "family": FAMILY,
    "aim": "Specified before reading 410 outcomes. Identify which pre-filter V input reaches one selected filtered value, holding all other values fixed. Test transmission to the predicted scalar through the two filtered values together. New 96 stem pairs for each of BD, JE, AC, no tuning.",
    "edges": "For j=61,63 enumerate the 16 subsets of j-3..j from old to recent, least significant bit first. Exchange only layer 38 value head 5 before native causal convolution. Restore every filtered V except j to recipient. Check full window equals peer at j exactly and blocking j recovers native. Rerun original scan with original Q,K,decay,beta and gate. Read final head 5 only. Check upstream and downstream restoration. Test bilateral equal-length controls at input of each single and full window. Per stage and endpoint use the same pooled dose checks as 410.",
    "pair": "Separately exchange the two filtered values together, their complement and all. Apply both rotations to all and the pair at the filtered values. Decompose the pair-induced final head change (recipient Q,K,gate) by the frozen 403 direction with signed matched rotations at both ends. No directional fitting. Test relative retention of the pair vs all and axis vs pair. Use 407's 17 split tests, with pair as whole. Report signed displacement descriptively.",
    "tests": "Each ordered last-label loss and its last minus first difference. Per slot require full >0 and both rotations, then each source alone and leave-one-out drop positive and single above both rotations. Evaluate its Shapley mean over 24 orders >0, larger than each other input, single >.8 full and |omitted| <.2 full. Test full filtered V >0 and above rotations. Pair only: positive, drop, above rotations, >.8 all, |omitted| <.2 all, higher than each single filtered site, both signs pair minus both singles. Use joint and scalar tests gated on respective controls as in 410 and 407. Do not infer location of a broader mechanism from the sizes. Strongest rival lead descriptive.",
    "cutoffs": "410 eligibility, matched control rules, and all four blocks plus two 1.2M bootstrap lower bounds, now .025/12288. Per metric 2*(3+4*11)+3+7+4+17=125. Add strict win exact sign tails vs native in both directions on both cues, 256 per cell. Total 12144. Require all eight cells on both metrics for panel-wide claims. Matching and original eligibility on both wordings and cues per verb. No selection by outcome.",
}


@lru_cache(maxsize=1)
def pairs():
    return prev.source.generate(SEED, (prev.source, prev.prev.prev, prev.prev, prev))


@lru_cache(maxsize=1)
def spec():
    past = prev.spec()
    return {
        "plan": lab_plan.digest(PLAN),
        "index": past["index"],
        "prior": past,
        "pairs": lab_plan.digest(pairs()),
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
