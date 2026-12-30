"""Test the archived candidate and control sets on new disjoint backgrounds."""

import hashlib
import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_spruce as old
from experiments.cale.causal_stats import check

fit, ROOT, PRIOR, FRAMES = old.fit, old.ROOT, old.PRIOR, old.FRAMES
NATIVE, FULL, FAMILY = old.NATIVE, old.FULL, 16384
PANELS, GROUPS = old.PANELS, old.GROUPS
LEVELS, SUFFIXES, SOURCES, ARMS, PATHS = (
    old.old.LEVELS,
    old.old.SUFFIXES,
    old.old.SOURCES,
    old.old.ARMS,
    old.old.PATHS,
)
SEED = 287887
CALIBRATION = "220ddacb7b2b0360c24a98905f55d6ea744cdbdb9c710ef4a318a0c1968e13ab"
SIZES = old.SIZES
SETS = tuple(side + str(n) for n in SIZES for side in ("T", "M"))
DROPS = tuple("drop" + k for k in SETS)
KEEPS = tuple("keep" + k for k in SETS)
WEIGHTS = tuple("zero" + k for k in SETS)
ROTATE = ("value", *DROPS[::2])
FACTOR = ("15", "0", "value", "gate", "both")
BASIC = (*FACTOR, *DROPS, *KEEPS)
EXTRA = (
    *(k + s for k in ROTATE for s in SUFFIXES[1:]),
    "act32",
    "up32",
    "act1",
    "up1",
    "scaled.plus",
    "scaled.minus",
    *WEIGHTS,
)


def arms(key):
    if key == NATIVE:
        return ("15", *WEIGHTS)
    return BASIC + EXTRA if key in LEVELS else BASIC


def selection(root=ROOT):
    raw = (root / "pivot-spruce.json").read_bytes()
    check(hashlib.sha256(raw).hexdigest() == CALIBRATION, "calibration digest")
    d = json.loads(raw)
    ids = d["targets"] + d["controls"]
    check(
        d["spec"] == old.spec()
        and len(set(ids)) == len(ids) == 64
        and all(type(i) is int and 0 <= i < 512 for i in ids),
        "selected channels",
    )
    return d["weights"], {
        side + str(n): d[k][:n]
        for n in SIZES
        for side, k in (("T", "targets"), ("M", "controls"))
    }


PLAN = {
    "version": 437,
    "seed": SEED,
    "calibration": CALIBRATION,
    "groups": GROUPS,
    "panels": PANELS,
    "frames": FRAMES,
    "family": FAMILY,
    "paths": PATHS,
    "sources": SOURCES,
    "sets": SETS,
    "rotate": ROTATE,
    "extra": EXTRA,
    "additional_controls": "In calibration channel 404 has much higher RMS change than closest available control 501. Before new data, add two controls sending the same 404 product change along either sign of 501 with its projection column normalized to 404 norm, all other products fixed at changed values. Compare each loss to dropT1, and separately split T1 by restoring the SiLU or up operand. Match applies before finite precision. Report pooled and individual realized displacement errors at the 38 output separately.",
    "sample": "433 generator with 96 new backgrounds excluding all prior middles, stems and full sets. All 4608 prompts. Primary AC, replication AC_BD, scope BD. Stem pairing and 4 wordings, first/last, natural swap and step 36, both orthogonal upstream controls, both layer 39 writes fixed or live. First and last use the same suffix intervention. All analyses reuse these data.",
    "437": "At layer 38 final token keep changed routed write, gains and residual. Compare fully changed (15) to restoring shared vector (value), external sigmoid (gate), both, or all MLP writes (0). Report both simple effects, interaction, and gate vs vector. Replace 1/8/32 post-SiLU products with original values (drop) and reverse by adding only those changed products to the original vector (keep). Compare T to disjoint same-size M, both orthogonal post-write rotations of T removal, corresponding input rotations and first. Also split T32 loss by restoring either SiLU output or up branch.",
    "438": "Zero the actual selected down-projection columns, T and M, only at this last-token projection with native or changed states fixed. Confirm zero-input equivalence, restore original checkpoint bytes and replay. Subtract the native score loss from the changed loss to isolate modulation. Check native drift, first and BD. Do not infer effects of a permanent all-token edit.",
    "439": "Use all 96 paired Y (second ending, C or D) signed logit advantages and asymmetry Y minus X, strict original winners for partner transitions and preservation. Signs at .025/16384 plus positive net in all four 24-stem blocks per wording/path/level. For selective Y loss require positive loss vs zero, M, first, both upstream and both downstream controls, matched pooled geometry, original eligibility and >=95% first retention on Y for both full and drop. Reinsertion and native-adjusted weight tests require positive effect over zero, M and first, valid inputs, eligible and >=95% relevant unasked or original Y retention. Separately test Y vs X, first, BD scope and actual reversals. Replication requires each wording. Report failed checks; score effects need not imply flips. Independent scalar audit.",
}


def history():
    seen, full, middle = old.old.history()
    for pair in old.pairs():
        for w in pair:
            seen.update((frozenset(w[:-1]), frozenset(w[1:])))
            full.add(frozenset(w))
            middle.add(frozenset(w[1:5]))
    check(len(middle) == 672, "prior middles")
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
