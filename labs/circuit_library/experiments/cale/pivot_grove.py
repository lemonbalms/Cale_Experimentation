"""Cross the components of the MLP38 response on independent paired backgrounds."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_elm as old
from experiments.cale.causal_stats import check

fit, ROOT, PRIOR, FRAMES = old.fit, old.ROOT, old.PRIOR, old.FRAMES
NATIVE, FULL, FAMILY = old.NATIVE, old.FULL, old.FAMILY
PANELS, GROUPS = old.PANELS, old.GROUPS
SEED = 287627
LEVELS = ("core", "36")
SUFFIXES = ("", ".plus", ".minus")
SOURCES = tuple(k + s for k in LEVELS for s in SUFFIXES)
ARMS = (NATIVE, FULL, *SOURCES)
BITS = {"input": 1, "route": 2, "shared": 4, "gain": 8}
BLOCKS = {"whole": 15, "value": 7, **BITS}
CORNERS = tuple(str(i) for i in range(16))
DETAIL = ("shared_value", "shared_gate", *(f"gain_{j}" for j in range(4)))
EXTRA = (*DETAIL, *(name + s for name in BLOCKS for s in SUFFIXES[1:]))
PATHS = ("held", "live")


def arms(key):
    return CORNERS + EXTRA if key in LEVELS else CORNERS


PLAN = {
    "version": 433,
    "seed": SEED,
    "groups": GROUPS,
    "panels": PANELS,
    "frames": FRAMES,
    "family": FAMILY,
    "paths": PATHS,
    "sources": SOURCES,
    "factors": BLOCKS,
    "supplement": EXTRA,
    "sample": "430 generator, same layout and exclusions extended through 430. New 96 matched backgrounds across BD, AC, AC with B or D leading. All four phrasings, both first/last, no sample filtering. AC is primary, AC_BD must replicate, BD checks scope. Last residual at 38/63 on the 414 unit axis in streams 0 and 2. Swap the natural coefficient or move 36 toward partner on both cues. Both perpendicular controls, one in each sense. Never change attention outputs at 38.",
    "433": "At fixed intervened residual compare both factors in the product of the MLP output vector and four injection gains, separately with both last-position writes of 39 fixed at native and both live. Replay native, fully intervened, fully clamped, undo and live logits exactly. Compare 15 vs 0, 15 vs 8 (value), 15 vs 7 (gain), also 7 vs 0 and 8 vs 0. Report transitions within original correct answers and recovery among those led astray. Strict full vocabulary. X means left endpoint (A or B), Y means right (C or D). Primary estimand is Y-oriented gap increase from opening a factor on last, secondary Y minus X increase. Test both signs for gap, asymmetry, correct gain and opposite transfer suppression. Also compare value and gain directly in both directions.",
    "434": "Complete 2^4 factorial at the same 38 residual. Bit 1 routed expert input, 2 routing (selected IDs with weights), 4 shared output including sigmoid gate, 8 four gains. Re-evaluate crossed inputs and routes in the fixed expert grid. Compare full vs each single clamp and each alone vs 0. Report marginal Y, X, Y minus X over all 24 orders and test both signs. Count replaced IDs and route weight L1. Separately clamp only shared output, shared gate and one gain stream at a time from full. These last six contrasts are descriptive.",
    "435": "For each block and configured condition compare opening from the full-minus-block state against zero, first cue, the two corresponding effects of rotating the upstream axis displacement and two rotations of the block removal at the same changed layer-38 output. All matched by worker and ending at 5% as in 430, require the native eligibility on both cues, first-cue correct retention >=95% in both full and ablated states of Y. Test Y and Y minus X separately. A block-specific Y gap restoration requires positive Y over zero and both downstream rotations. Upstream specificity additionally requires both input rotations. Last-task specificity further requires beating first cue. Require corresponding signs on Y minus X separately for directional selectivity. Task-specific and transfer claims are distinct. Reject a four-wording claim if even one misses. Do not infer no effect from a failed contrast. Report all misses. Counts conditional on original wins, failures scored zero in tests. No inference of independence across contexts.",
    "statistics": "Exact paired signs at .025/16384, net positive in each of four 24-stem blocks. Both signs for descriptive comparisons specified above, one-sided positive for comparisons to controls. Per wording, endpoint contrasts within paired stems. Limit the joint family to 16384 tests. All three analyses reuse the same sample.",
}


def history():
    seen, full, middle = old.history()
    for pair in old.pairs():
        for w in pair:
            seen.update((frozenset(w[:-1]), frozenset(w[1:])))
            full.add(frozenset(w))
            middle.add(frozenset(w[1:5]))
    check(len(middle) == 576, "prior middles")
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
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
