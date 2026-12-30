"""Disjoint confirmation of carry streams and a protected single-row edit."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_aspen as old
from experiments.cale.causal_stats import check

fit, ROOT, PRIOR, FRAMES = old.fit, old.ROOT, old.PRIOR, old.FRAMES
PANELS, GROUPS, NATIVE, FULL, TARGET = (
    old.PANELS,
    old.GROUPS,
    old.NATIVE,
    old.FULL,
    old.TARGET,
)
SEED = 289309
FAMILY = 16384
RIDGE = 0.01
PULSE = 36.0
SWAPS = ("core", "pulse")
NULLS = ("plus", "minus")
SOURCES = tuple(
    label + suffix for label in SWAPS for suffix in ("", ".plus", ".minus")
) + ("bd",)
ARMS = (NATIVE, FULL, *SOURCES)
MASKS = {"zero": 0, "s0": 1, "s3": 8, "pair": 9, "other": 6, "direct": 15}
EDITS = ("bare", "clean", "protected", "half", "amplify", "plus", "minus")
CONDITIONS = ("original", *EDITS, "restore")
PRIMARY = ("drop", "live", "pair", "other", "direct")


def states(k):
    if k in SWAPS:
        return (*PRIMARY, "s0", "s3")
    return PRIMARY if k.split(".")[0] in SWAPS else ("drop", "live")


def variants(k, state):
    if k == NATIVE or (k in SWAPS and state in PRIMARY):
        return CONDITIONS
    return ("original", "protected", "restore")


PLAN = {
    "version": 453,
    "seed": SEED,
    "family": FAMILY,
    "target": TARGET,
    "frames": FRAMES,
    "panels": PANELS,
    "groups": GROUPS,
    "ridge": RIDGE,
    "pulse": PULSE,
    "arms": ARMS,
    "masks": MASKS,
    "edits": EDITS,
    "conditions": {k: {s: variants(k, s) for s in states(k)} for k in SOURCES},
    "sample": "Hold out 96 middles from all earlier sets including 449, split by stem. Ordinary AC (primary), ordinary BD (scope), AC with B/D starts (replication). Four wordings first vs last. Track A through D, first item and strict full-vocabulary top two. No filter for logit effects. Archive 449 used exclusively for calibration, all three jobs, no outcome selection. All tests share these 96 stems.",
    "453": "Freeze layer 39 writes at swapped input with channel 404 fixed at its own unswapped product. Reopen exact direct streams {0,3} vs {1,2}, singles 0,3, all four, or recalculate layer 39. Target last C. Test pair gain C-A over zero, complement, and first. Test strict same-item C recoveries vs complement among original C wins switched to A at drop (zeros elsewhere). Report overlap with live and joint-only counts. Separately test complementary gains, neither saturation nor disjointness inferred.",
    "454": "Precompute actual C decoder row edits. d=449 unit RMS-scaled shared down column. Remove C projection on d either directly, minimizing regularized mean squared shift for all clean calibration states, or protecting both clean and clamped core states equally (primary). Ridge .01 times mean diagonal of uncentered second moment. Fix scale to remove entire projection, compare half, sign reversed and two equal-norm opposite protected perpendicular controls. Freeze before new data. Only C logits may change. Require matching norms, orthogonality and d projection within .05, binary exact restoration with separately persisted component. Measure validity separately from selective pathway effects.",
    "455": "Repeat using a fixed +36 displacement towards A on AC axis for every item without partner dependence, and both signs of equal-distance perpendicular perturbations for core and pulse. Also test paired BD-axis swaps. Re-evaluate native, clamped, live, pair, complement, direct states after C edit. Primary contrasts decrease of C-A response live and direct over zero, absolute readout and upstream controls and first. Require >=95% original correct retention and <=0.5 average absolute C drift of protected and readout controls on each ending, first and last, plus <=0.5 mean absolute drift on target clamped origin for protected. Evaluate each swap separately, require valid native and input geometry. Stronger action claim requires loss of original live rescues vs both readout nulls. Independently test strict raw live C change under one fixed edit vs native drift, readout nulls and both upstream controls. Report amplification, off-target conditions and absolute drifts even on failure.",
    "456": "All signed tests on 96 matched stems in each wording using one-sided exact tails discarding ties at p<.025/16384 and positive balance within each of four sequential blocks of 24. Never pool wording replicates. Require all four separately. Single-input treatment uses only its input and frozen parameters. Channel clamping and patching are diagnostic counterfactuals. Replay tokens, per-source hashes, component undo and paired tests. Scope limited to last-token readout and full-vocabulary scores at the measured position.",
}


def history():
    seen, full, middle = old.history()
    for pair in old.pairs():
        for w in pair:
            seen.update((frozenset(w[:-1]), frozenset(w[1:])))
            full.add(frozenset(w))
            middle.add(frozenset(w[1:5]))
    check(len(middle) == 1056, "prior middles")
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
