"""Dissect signed channel values, causal messages, and the decision boundary."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_willow as old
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
LEVELS, SUFFIXES = old.LEVELS, old.SUFFIXES
TARGET = old.TARGET
SEED = 288431
FAMILY = 16384
CONTEXTS = (NATIVE, *LEVELS)
SCALES = (3, 10)
SIGNS = ("neg", "pos")
DIRECTIONS = ("real", "orth")
TARGETS = (1.5, 3.0)
SPLIT = {"attention": 1, "routed": 2, "shared": 4, "gain": 8}
MESSAGES = {"carry": 1, "attention": 2, "routed": 4, "shared": 8, "gain": 16}
FIXED = tuple(f"{d}.{n}.{q}" for d in DIRECTIONS for n in SCALES for q in SIGNS)
REFERENCES = ("base", "drop")


def arms(k):
    if k in CONTEXTS:
        return (
            "base",
            "invert",
            "zero",
            *FIXED,
            *(() if k == NATIVE else ("drop", "sign", "size")),
        )
    return ("base", "drop")


PLAN = {
    "version": 445,
    "seed": SEED,
    "family": FAMILY,
    "groups": GROUPS,
    "panels": PANELS,
    "frames": FRAMES,
    "target": TARGET,
    "cells": {k: arms(k) for k in (NATIVE, *SOURCES)},
    "conditional": SPLIT,
    "messages": MESSAGES,
    "margin": TARGETS,
    "scope": "One independent set of 96 backgrounds excluding earlier middle, five- and six-letter sets. Primary AC natural coefficient transfer last cue, then AC_BD. BD scope, first cue, native and 36, both input rotations. Count each wording separately. X denotes the left letter, Y the right.",
    "445": "At the final token change just the 404 post-SiLU product. Compare Y-X scores at -3/+3, -10/+10, zero, actual sign inversion. Repeat signed levels with a genuine temporary orthogonal output column with equal norm and restore. Report realized lengths after injection. Require negative minus positive advantage vs zero and absolute orthogonal effect, both signed same-sign dose tests (negative grows, positive falls) vs zero and absolute orthogonal dose, retained >=95% of first native Y wins, eligible native baselines, orthogonal column and pooled post-write distances within .05. Distinguish Y preference from dependence on true label or cue. Also report first and X. For swaps, cross native and changed signs and absolute sizes, zero takes positive sign. Split the drop-to-base gap by averaging the two orders, test both effects, their difference and interaction. Compare total against first and upstream rotations. Test real native inversion separately. No sign inference from raw correlations.",
    "446": "For base vs drop conditionally recompute 39 attention from its actual input or use original write, then recompute routed, gated shared and gain on this exact state, independently replacing disabled outputs by original ones. Compute all 16 gaps. Report both simple effects, exact four-factor Shapley changes to base score and drop sensitivity. Contrast opposing directions and interaction. In a second 32-cell grid independently replace the five already calculated live messages of drop with base, including residual carry. Test Shapley components vs zero and first and sum to full difference. This latter grid holds other messages fixed rather than propagating inputs. No route-selection inference.",
    "447": "Match pre-drop Y-X to +1.5 and +3 for held and live by an additive intervention on the actual final mixer vector along the difference of the two output rows. Use the identical FP64 vector on the corresponding drop input before BF16 rounding. Repeat with both signs of a matched orthogonal direction. Rerun full vocabulary. Require both paths within .25 of target and .25 of each other for >=90% of originally correct Y per wording. Count strict Y to X transitions only among original Y winners. Test paired live-minus-held gap loss, strict transition difference and difference from unadjusted and both rotations without selection on matching. Report matched subset, competing winners and failure rates separately. These are answer-aware diagnostic interventions.",
    "448": "Paired exact one-sided sign tests, two signs where reported, p < .025/16384 and net positive in each block of 24 stems, all four wordings for a replicated direction. Only Y tests for score direction unless specified, do not pool. Verify weight identities, restoration, route and input inventory, all endpoints, raw cross-table counts and tests independently. Lack of a pass does not establish equivalence.",
}


def history():
    seen, full, middle = old.history()
    for pair in old.pairs():
        for w in pair:
            seen.update((frozenset(w[:-1]), frozenset(w[1:])))
            full.add(frozenset(w))
            middle.add(frozenset(w[1:5]))
    check(len(middle) == 864, "prior middles")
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
