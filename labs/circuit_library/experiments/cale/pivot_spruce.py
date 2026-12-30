"""Choose channels on the archived Grove panel before exposing new lists."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_grove as old

ROOT, PRIOR, FRAMES = old.ROOT, old.PRIOR, old.FRAMES
NATIVE, FULL = old.NATIVE, old.FULL
PANELS, GROUPS, fit = old.PANELS, old.GROUPS, old.fit
pairs = old.pairs
SIZES = (1, 8, 32)
SCAN = (9, 11, 13, 15)
PLAN = {
    "version": 436,
    "panels": PANELS,
    "frames": FRAMES,
    "scan": SCAN,
    "sizes": SIZES,
    "calibration": "Replay 433 on its own lists. On plain AC last, each of 512 shared MLP38 intermediate channels in turn is replaced by the native post-SiLU product at the final token of the natural 414 axis swap. Keep changed routed output, shared sigmoid and stream gains. Reproject with the original down matrix, 39 writes clamped to each native prompt, retain mixer and LM head. Check the reassembly against the native implementation. Never condition on accuracy. Report the paired original and clamped A/C logits per case.",
    "selection": "Rank by mean full minus single-clamp C-A gap on the 384 C prompts only, decreasing, ties by channel index. Lock nested 1,8,32 sets. For each ranked channel in order greedily pair a distinct control outside top 32 minimizing sum of squared log ratios of the down-column norm, native channel RMS and intervention-difference RMS across the same 384 cases, each floored at 1e-10, ties by index. Record match errors. No effects on test lists enter selection. No claim from calibration.",
    "validation": "New backgrounds disjoint from 433. Factor the shared branch into vector and external gate. For the nested targets and controls test internal state removal and reinsertion, direct dose rotations and physical down-column removal with restoration. Separate held and recomputed layer 39, unasked position, fixed 36 and natural steps, BD and both AC backgrounds.",
}


@lru_cache(maxsize=1)
def spec():
    prior = old.spec()
    return {
        "index": prior["index"],
        "prior": prior,
        "plan": lab_plan.digest(PLAN),
        "pairs": lab_plan.digest(pairs()),
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
