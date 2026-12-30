"""Fixed readout replication and equal-distance, matched-context path interventions."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_flint as old
from experiments.cale.causal_stats import check

fit, ROOT, PRIOR, FRAMES = old.fit, old.ROOT, old.PRIOR, old.FRAMES
NATIVE, FULL, FAMILY = old.NATIVE, old.FULL, old.FAMILY
PANELS = ("BD", "AC", "AC")
GROUPS = ("BD", "AC", "AC_BD")
SEED = 287437
MODE = "tight.2"
LENGTHS = (24, 36, 48)
LEVELS = ("core", *(str(x) for x in LENGTHS))
SUFFIXES = ("", ".plus", ".minus")
SOURCES = tuple(k + s for k in LEVELS for s in SUFFIXES)
ARMS = (NATIVE, FULL, *SOURCES)
BITS = {"mlp38": 1, "attention39": 2, "mlp39": 4}

PLAN = {
    "version": 430,
    "seed": SEED,
    "frames": FRAMES,
    "groups": GROUPS,
    "panels": PANELS,
    "family": FAMILY,
    "BD": MODE,
    "AC": ARMS,
    "bits": BITS,
    "sample": "96 new middles, same order across lists. Exclude all five-letter prefix and suffix sets and complete sets from history through 427, middle sets through 421/424/427. BD and AC have identical first five letters drawn outside ABCD. In AC_BD only the first item is replaced by B or D, alternating. Keep all trials. Pair by stem, split four blocks of 24, never treat prompts on the same list as independent.",
    "430": "Replicate 427/428 BD own two-row edit, frozen tight.2 only for inference. Same exact eligibility, full, core, held, complementary rescues, both rotations, first control, actual BF16 parameters and every strong gate as in 427/428, including 95% retention on both cues, 95% transfers restored and 90% clean gaps within one logit. Save same worker format. No refit or reselection.",
    "431": "AC with and without BD start. At 38 residual streams 0+2 position 63 swap the 414 projected coefficient or step 24/36/48 toward the other endpoint on that axis, subtracting for A and adding for C (also on first cue). Include both signed perpendicular turns at each length, keep gains with each write. Evaluate all 8 masks for all treatments and cues. 0 clamps all three last-position products to clean, 7 recomputes all. Verify exact direct path, prefix, reopening and restoration. Require 5% rotation geometry and fixed length accuracy by worker and letter. Report individual misses and orientation.",
    "432": "Oriented gap = own minus partner logit. Compare C minus A native gap, C minus A edited gap, A minus C loss of gap (native minus edited), A minus C paired reversals and full-vocabulary transfers T among original strict wins (failures counted as zero). Partition non-partner outcomes including ties. Test both signs on all 96 pairs per wording. For each write report opening alone and dropping from full and the exact order-averaged marginal over its four backgrounds on gap loss. Test both directions of the latter separately for A, C, and A minus C. Assess change of loss and transfer asymmetry from replacing the first letter with B or D at masks 0 and 7.",
    "controls": "Test each gap loss against zero, both same-mask rotations and first cue. To call a response specific require all four checks, eligible original first and last per 427, matched geometry and >=95% of correct first answers retained under that intervention. Also contrast A-minus-C gap loss with each rotation and first cue in both directions. Report directional results separately from specificity. Require every wording in each context at a given dose, report contexts and doses separately. Do not infer absence from failure.",
    "statistics": "Exact one-sided sign tails strictly below .025/16384 with net positive count in each block as in 427. Bound all tests jointly. Individual counts and means descriptive. Preselected readout and path analysis are on the same new 96 backgrounds.",
}


def history():
    seen, full, middle = old.old.history()
    for pair in (*old.old.pairs(), *old.pairs()):
        for w in pair:
            seen.update((frozenset(w[:-1]), frozenset(w[1:])))
            full.add(frozenset(w))
            middle.add(frozenset(w[1:5]))
    check(len(middle) == 480, "prior middles")
    return seen, full, middle


@lru_cache(maxsize=1)
def pairs():
    seen, full, middle = history()
    rng = random.Random(SEED)
    alphabet = "EFGHIJKLMNOPQRSTUVWXYZ"
    pool = list(itertools.combinations(alphabet, 4))
    rng.shuffle(pool)
    groups = [[] for _ in PANELS]
    for mid in pool:
        if frozenset(mid) in middle:
            continue
        m = "".join(rng.sample(mid, 4))
        prime = "BD"[len(groups[0]) % 2]
        for y in rng.sample(alphabet, len(alphabet)):
            if y in m:
                continue
            five = {frozenset(m + c) for c in y + "ABCD"}
            stems = (y + m, y + m, prime + m)
            six = {
                frozenset(s + c)
                for s, panel in zip(stems, PANELS, strict=True)
                for c in panel
            }
            if not seen.isdisjoint(five) or not full.isdisjoint(six):
                continue
            order = rng.sample(range(2), 2)
            for group, s, panel in zip(groups, stems, PANELS, strict=True):
                group.append([s + panel[k] for k in order])
            seen.update(five)
            full.update(six)
            break
        if len(groups[0]) == 96:
            break
    check(all(len(x) == 96 for x in groups), "new sample")
    return list(itertools.chain.from_iterable(groups))


@lru_cache(maxsize=1)
def spec():
    prev = old.spec()
    return {
        "prior": prev,
        "index": prev["index"],
        "plan": lab_plan.digest(PLAN),
        "pairs": lab_plan.digest(pairs()),
        "calibration": old.CALIBRATION,
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
