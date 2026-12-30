"""Transfer archived input-row edits and trace the channel through the last layer."""

import hashlib
import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_birch as old
from experiments.cale.causal_stats import check

fit, ROOT, PRIOR, FRAMES = old.fit, old.ROOT, old.PRIOR, old.FRAMES
PANELS, GROUPS, NATIVE, FULL, ARMS, SOURCES = (
    old.PANELS,
    old.GROUPS,
    old.NATIVE,
    old.FULL,
    old.ARMS,
    old.SOURCES,
)
LEVELS, SUFFIXES = old.old.LEVELS, old.old.SUFFIXES
TARGET = old.TARGET
SEED = 288167
FAMILY = 16384
CALIBRATION = "fcd3d88c13d5ba083c5000468c923f6e5e0499e1c1a5d94997c6e71897c123b7"
MODES = ("plain", "shield", "plus", "minus")
PARTS = ("gate", "up", "both")
WEIGHT = tuple(f"{mode}.{part}" for mode in MODES for part in PARTS)
PATHS = ("held", "attention", "mlp", "live")
SETS = ("one", "seven", "eight", "other")
ROTATE = ("drop.one", "drop.seven")
BASE = ("15", "value", *(verb + "." + k for verb in ("drop", "keep") for k in SETS))
EXTRA = ("clamp.gate", "clamp.up", *(k + side for k in ROTATE for side in SUFFIXES[1:]))


def arms(k):
    if k == NATIVE:
        return ("15", "zero", *WEIGHT)
    if k in LEVELS:
        return (*BASE, *EXTRA, "zero", *WEIGHT)
    return ("15", "drop.one", "drop.seven", "drop.eight")


def selection(root=ROOT):
    raw = (root / "pivot-birch.json").read_bytes()
    d = json.loads(raw)
    weights, z = old.old.selection(root)
    check(
        hashlib.sha256(raw).hexdigest() == CALIBRATION
        and d["spec"] == old.spec()
        and d["weights"] == weights
        and tuple(d["edits"]) == MODES
        and z["T1"] == [TARGET],
        "locked calibration",
    )
    return (
        weights,
        d["edits"],
        {"one": z["T1"], "seven": z["T8"][1:], "eight": z["T8"], "other": z["M1"]},
    )


PLAN = {
    "version": 441,
    "seed": SEED,
    "family": FAMILY,
    "calibration": CALIBRATION,
    "frames": FRAMES,
    "panels": PANELS,
    "groups": GROUPS,
    "conditions": {k: arms(k) for k in (NATIVE, *SOURCES)},
    "paths": PATHS,
    "sample": "New 96 backgrounds, no middles, five or six sets from 437 and earlier. Primary AC natural last with layer 39 live, replicate AC_BD. BD scope. First cue, fixed 36, perpendicular controls on both input and post-write, 404 vs 501. No accuracy selection for logits. All analyses use one panel.",
    "441": "Intervene in 404 at final token of 38. Change one or both actual input rows by each frozen increment, separately at native and altered inputs. Compare gate and up clamping to data-dependent and fixed weight effects. For shield, check suppressed raw and product response changes and difference of score losses (after minus before swap) vs 0, both matched perpendicular signs and first. Require pooled edit norms and cosines within .05, original and first Y accuracy retention >=.95, valid input geometry, original eligibility. Report unadjusted loss, eligibility, native drift and simple direction also. Zero either row and the output column separately to check equality, replay checkpoint and logits.",
    "442": "Remove 404 vs the other seven in the top eight factorially and reinsert on native shared background. Compare signed Y losses to first, to upstream and downstream orthogonal rotations, 404 to 501. Test the conditional effects on both backgrounds, nonadditivity, partner flips, compare to BD. Preserve >=95% first Y and require pooled geometry. Separate joint changes from independently additive effects.",
    "443": "Cross held vs recomputed attention and MLP products of 39. Follow 404 drop, native shared-vector restoration and recovery, signed gaps, original strict wins, strict rival and all-token leads. Measure both simple effects and interaction in the 404 loss, also levels before removal. Compare same stems across paths with identical original native margins. Report native Y wins where pre-removal full-shift Y minus X differs by <=0.25 between held and live, plus equal-margin score-only sensitivity at a fixed +1.5 and at the two-path mean. Do not claim actual flips from adjusted logits. Report support, flag below 24 of 96 per wording, and separate answer margins vs best rival from Y-X.",
    "gates": "Shield suppression requires smaller absolute operand change (gate row raw, up row raw, or product for both) vs original and both nulls. 404 loss requires exceeding 501. Compare all listed primary tests on Y at each path. Margin match on originally correct Y by the full-intervention Y-X gap before drop. Fixed shifts below common positive lead are descriptive sensitivities, not model interventions.",
    "444": "Replay from compact scores and token order independently. One-sided exact paired signs per ending Y against its paired alternatives, .025/16384 and net positive in all four 24-stem blocks, each wording separately. No pooling to claim replication. Zero or failed test is inconclusive. Do not interpret the intervention as permanent all-token pruning.",
}


def history():
    seen, full, middle = old.old.history()
    for pair in old.pairs():
        for w in pair:
            seen.update((frozenset(w[:-1]), frozenset(w[1:])))
            full.add(frozenset(w))
            middle.add(frozenset(w[1:5]))
    check(len(middle) == 768, "prior middles")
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
        "calibration": CALIBRATION,
        "prior": prev,
        "index": prev["index"],
        "plan": lab_plan.digest(PLAN),
        "pairs": lab_plan.digest(pairs()),
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
