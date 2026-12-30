"""Prospective transfer to new strings, instructions and internal positions."""

import json
import random
import string
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_chervil as old
from experiments.cale import pivot_corners as prompts
from experiments.cale.causal_stats import check

ROOT = old.ROOT
SEED = 778589
FAMILY = old.FAMILY
READER = "acb95043c1a3da73eb0bd636cc7f6dc38470d7f35c67ea453602412daae26f01"
CODES = ("F", "M", "L", "N")
CUES = ("first", "inner", "last")
TEMPLATES = (
    "From the list below, state the {} item exactly. Reply with just one uppercase letter.",
    "In the sequence below, print the {} letter only. Respond with a single uppercase letter.",
)
LABELS = ("state", "print")
GROUPS = old.GROUPS
CELLS = ("HH", "HZ", "ZH", "full")
DIFS = {"off223": ("HH", "ZH"), "off140": ("HH", "HZ"), "other": ("full", "HH")}
EFFECTS = (*CELLS, *DIFS)
ARMS = tuple(k + c for k in CELLS for c in "DB")
FIELDS = ("B", "B64", "strict", "margin")
TAILS = 6 * 12 * 4 * 2 * len(EFFECTS) * len(FIELDS)
PLAN = {
    "study": 589,
    "seed": SEED,
    "prior": lab_plan.digest(old.PLAN),
    "reader": READER,
    "cues": CUES,
    "templates": TEMPLATES,
    "cells": CELLS,
    "differences": DIFS,
    "fields": FIELDS,
    "codes": CODES,
    "tests": TAILS,
    "family": FAMILY,
    "589": "192 unseen unordered six-letter sets per condition (B present or absent), uppercase without D. Starting at F, exchange B with the third or fourth position M and last L while keeping the same letter set. N replaces B with a sixth letter. Ask first, inner or last on the identical list, two unseen templates, two panels of 96, inner split 48/48. No exclusions. Seal the exact 585 reader before scoring. Fit two independent one-variable thresholds only to the 3072 original 585 inputs using the raw dot products of its two BF16 rows. Choose direction and threshold by balanced hits, largest separating gap then lower threshold, prefer positive orientation on ties. No training on new stimuli.",
    "590": "Predict B vs other, sign of the actual product contrast, and sign of HH B-logit contrast independently. Require 87 of 96 in every panel by wording by cue by code, and 44 of 48 when split by inner position. Ties count as misses. Report the same threshold for single-row comparators, B presence and always other. Compare exact classifications with original model choices where its B decision disagrees with task truth. Descriptive tests only. Keep subthreshold cells and wrong model answers.",
    "591": "Apply both frozen codes under the two 585 control families. Retain host levels everywhere. HH changes 223 and 140, HZ only 223, ZH only 140. Full changes all 512. Compare D minus B on B logit, B dot product recomputed in FP64 from the identical final mixer vector, strict correctness and margin. Require positive HH and ZH and positive off140 for B targets, negative on non-B, independently in each placement. Off223, joint vs full and neutral conditions reported regardless. Require 80/96 native wins and 17/24 in every quarter with positive mean margins, matched U, BF16 matched input controls (0.95 to 1.05 and rotation abs cosine <=.05). Two controls per family, both wordings and both panels, exact tests at .025/131072, 10000 paired resamples.",
    "592": "Recompute all old 585 HH,HZ,ZH from frozen original private states and confirm agreement. For old and new HH ties separate higher-precision final-head sign recovery from ZH response after blocking 223, and test their combination. Verify high-precision dot reliability against the BF16 head, including tie and wrong-sign counts. No inference of general accuracy from a readout. Verify all restored logits and original checkpoint rows.",
}


def position(i):
    return (0, 2 + i // 6 % 2, 5)[i % 3]


def variants(w, side):
    result = []
    for j in (0, 2 + side, 5):
        seq = list("B" + w[1:])
        seq[0], seq[j] = seq[j], seq[0]
        result.append("".join(seq))
    return [*result, w]


@lru_cache(maxsize=1)
def stems():
    _, six, _ = old.history()
    for panel in (0, 1):
        for bound in (0, 1):
            six.update(frozenset(x) for pair in old.words(panel, bound) for x in pair)
    prior = {frozenset(c.upper() for c in row) for row in six}
    letters = string.ascii_uppercase[4:]
    rng = random.Random(SEED)
    result = []
    for _ in range(100000):
        w = "".join(rng.sample(letters, 6))
        signatures = {frozenset(w), frozenset("B" + w[1:])}
        if prior.isdisjoint(signatures):
            prior.update(signatures)
            result.append(w)
            if len(result) == 192:
                return result
    raise RuntimeError("insufficient disjoint sets")


def words(i):
    n = i // 12 * 96
    side = i // 6 % 2
    return [variants(w, side) for w in stems()[n + side : n + 96 : 2]]


def encode(tok, job):
    task = prompts.prev.prev.prev.p.task.encode
    result = []
    for i in range(24):
        text = TEMPLATES[i // 3 % 2]
        cue = ("first", "third" if i // 6 % 2 == 0 else "fourth", "last")[i % 3]
        template = ((text, (cue, "last")),)
        ref = task(tok, "ABCDEF", template)[0]
        check(
            len(ref) == 64
            and ref[23]
            == {"first": 1118, "third": 4688, "fourth": 11400, "last": 1483}[cue],
            "cue",
        )
        rows = []
        for group in words(i)[job::3]:
            for word in group:
                seq = task(tok, word, template)[0]
                expected = ref.copy()
                expected[40:56:3] = [ord(c) - 33 for c in word]
                check(seq == expected, "verified letter alignment")
                rows.append(seq)
        check(len(rows) == 64, "frame")
        result.append(rows)
    return result


@lru_cache(maxsize=1)
def spec():
    ref = old.spec()
    check(
        ref == json.loads((ROOT / "pivot-chervil-inputs.json").read_bytes())
        and TAILS <= FAMILY,
        "design",
    )
    return {
        "index": ref["index"],
        "previous": lab_plan.digest(ref),
        "plan": lab_plan.digest(PLAN),
        "block": 0,
        "pairs": lab_plan.digest(stems()),
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
