"""Isolate output letters, four direct streams and a parameter path to the decoder."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_maple as old
from experiments.cale.causal_stats import check

fit, ROOT, PRIOR, FRAMES = old.fit, old.ROOT, old.PRIOR, old.FRAMES
PANELS, GROUPS, NATIVE, FULL, TARGET = (
    old.PANELS,
    old.GROUPS,
    old.NATIVE,
    old.FULL,
    old.TARGET,
)
SEED = 288907
FAMILY = 16384
DIRECT = {"s0": 1, "s1": 2, "s2": 4, "s3": 8, "rms": 16, "gate": 32}
SCENARIOS = ("natural", "fixed")
LEVELS = ("core", "bd")
SWAPS = ("parallel", "cross")
EDITS = ("A", "C", "joint", "plus", "minus")
FIXED = ("neg", "pos", "orth.neg", "orth.pos")
READS = ("native", "drop", "base", "neg", "pos", "direct", "fixed")


def sources(i):
    return ("core", "core.plus", "core.minus", "bd", *(SWAPS if i < 16 else ()))


def arms(i):
    return (NATIVE, FULL, *sources(i))


def cells(k):
    if k == NATIVE:
        return ("base", "zero", *FIXED)
    if k == "core":
        return ("base", "drop", "zero", *FIXED)
    if k in SWAPS or k == "bd":
        return ("base", "drop", "neg", "pos")
    return ("base", "drop")


PLAN = {
    "version": 449,
    "seed": SEED,
    "family": FAMILY,
    "panels": PANELS,
    "frames": FRAMES,
    "groups": GROUPS,
    "target": TARGET,
    "arms": [arms(i) for i in (0, 8, 16)],
    "grid": DIRECT,
    "scenarios": SCENARIOS,
    "edits": EDITS,
    "readout": READS,
    "presets": {k: cells(k) for k in (NATIVE, *sources(0))},
    "sample": "New 96 shared backgrounds. Six letters with only the last token changed between A,B,C,D in the ordinary panels. Third AC panel starts with B/D for replication. Four wordings on the same 96, first cue as task control. Repeat the old 445 layout, excluding its middles and all prior five/six sets. Center scores against the mean over uppercase E through Z to assess common shifts. Primary C ending in AC, then AC_BD. Report all four output letters, first item, all 26 in main arms and full vocabulary strict winners. No selection for score contrasts.",
    "449": "Swap a single coefficient in streams 0,2 at attention38 residual using the same pre-existing AC axis across all six unordered pairs (parallel AB/CD, cross AD/BC, core AC/BD). Repeat own pair using the BD axis as scope comparison. Record 404 product and pair-specific outcome. Compare negative ten minus positive ten, orthogonal output column, natural response vs fixing product at pre-swap value. Compare raw and E:Z-centered A decrease, C increase and C-A change for either ending. Report first. Compare with absolute control effects (signed column swap on actual shared output for fixed dose, both perpendicular upstream swaps for natural). Across pairs, classify a letter-specific orientation only if effect holds for that single letter vs zero and centered for each wording. Correctness and specificity require independent evidence. Always report raw, centered and contextual responses.",
    "450": "On the AC-axis core, use drop as origin and base as target, or +10 as origin and -10 as target. Freeze both 39 writes at the origin, transfer all 16 subsets of the four 38 carry streams, recalculate the actual final mixer. Also cross 64 masks of the four direct values plus all normalization factors and all gates independently. Verify both endpoints and compute Shapley contributions to A suppression, C enhancement and C-A. Test over zero and first. Recompute exact full vocabulary after every mask and track strict rescues from the rival. Compare largest stream to all others without choosing it in advance. Do not treat a post hoc winner as universal.",
    "451": "Preselect d = normalize(column 404 of the shared 38 down projection times the four-stream mean learned final mixer RMS scale, including the unit offset). No prompt fits. Remove each decoder row's component on d for A and C separately and together, and change both in either sign of a matched perpendicular direction with the same respective row distances. Use the real LM head, same rows for every state. Require weight restoration and unchanged logits outside edited rows, verify single and joint edits agree rowwise. Measure clean drift and strict winners; test attenuation of the fixed-dose and natural A,C and gap changes, live and direct, vs zero and both controls, independent of plain baseline change. Require .05 realized relative norm and cosine error bounds and >=95% retention of clean correct Y last and first for selective transfer. Failure is inconclusive. Include raw projections and output changes but no full weight tensors.",
    "452": "All one-sided tests on 96 independent paired stems per wording, exact sign tails excluding ties at p<.025/16384 with positive net signs in all four blocks of 24; replication requires all four wordings. Use sign reversal for opposite tests and do not pool prompts. Verify compact scores, masks, identity and readout restoration, baseline eligibility and equal treatment distances. Require native eligibility and physical write geometry after injection (pooled ratio and cosine within .05) for control-qualified directional claims. Replicate AC_BD and report scope failures. Independent token replay and audit.",
}


def history():
    seen, full, middle = old.history()
    for pair in old.pairs():
        for w in pair:
            seen.update((frozenset(w[:-1]), frozenset(w[1:])))
            full.add(frozenset(w))
            middle.add(frozenset(w[1:5]))
    check(len(middle) == 960, "prior middles")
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
