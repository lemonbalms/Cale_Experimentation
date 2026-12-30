"""Pre-product interventions at fixed increments, edge sources and live repair."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_beech as old
from experiments.cale.causal_stats import check

ROOT, PRIOR, FRAMES, CAL, EDITS = old.ROOT, old.PRIOR, old.FRAMES, old.CAL, old.EDITS
SEED, FAMILY = 294101, 131072
NATIVE, FULL, IDS = old.NATIVE, old.FULL, old.IDS
SOURCES = ("pulse", "pulse.plus", "pulse.minus")
ARMS = (NATIVE, FULL, *SOURCES)
PANELS = ("primary", "repeat", "replay")
FACTORS = old.FACTORS
BASES = ("self", "other", "direct", "attention", "act", "up")
CELLS = tuple(
    (b, f) for b in BASES for f in FACTORS if b in ("self", "other") or f != "58"
)
EDGES = tuple(f"z{i}m{j}" for i in range(4) for j in range(4))
WRITES = ("58", "82", "pair", "shared", "routed", "gain", "content", "except_pair")
REPAIR = EDGES + WRITES
PLAN = {
    "index": 473,
    "seed": SEED,
    "family": FAMILY,
    "frames": FRAMES,
    "calibration": CAL,
    "sources": SOURCES,
    "columns": IDS,
    "cells": CELLS,
    "edges": EDGES,
    "writes": WRITES,
    "panels": PANELS,
    "473": "Fix channels 58 and 82. Use new disjoint primary and replication AC panels of 96, then replay the first 96 of 469 solely for auditing. Four paired first/last wordings, all C endings, no correctness filter. Exact +36 AC bypass edit in streams 0 and 2 with 38 MLP held native for operand transfers. Hold other 39 products, route outputs, outer gate, gain and residual native. Recombine BF16 SiLU and up operands BEFORE multiplying. Cross both clean starting cues and both increment cues on each host. Subtract the matched zero-increment score, not the native score of an unpatched host. Predict 82 product falls from first starts and rises from last starts for BOTH increments. Independently test whether this also transfers to S and native C logits, singly or with 58. S=C(original)-C(protected).",
    "474": "Locate the baseline contrast with both 2x2 swaps. Use self or twin SiLU and up individually. Separately swap incoming direct residual or complete attention write (including gain) between the two clean cues, recomputing 39 MLP inputs. Change only the resulting starting operands on the fixed host. Attribute self minus other by averaging the two orders of substitution. Require a component to beat zero, absolute competing contribution, and corresponding upstream controls for both increments on both hosts before identifying a dominant source. Use the same test on product, S and C. Report full decomposition even if unsigned.",
    "475": "At live +36 including 38 MLP, cross clean vs perturbed direct residual and attention into the last residual sum (z), independently into the final MLP including its gain (m). Bit 1 restores direct, bit 2 attention, 3 both. Test each of 16 corrections of z and m against live. Full undo is an identity check. Require increased strict wins and correct margin vs rotations across both independent panels and all four wordings for native rescue. Record lost, recovered previously correct, unrecovered, new losses, initially wrong and newly correct separately. Distinguish clean answer errors from induced ones.",
    "476": "With residual sum kept live, restore 58, 82, both, shared write including its gate, routed write, gain or both writes without gain. Compare full MLP rescue to all clean MLP except the two products. Verify native decoder, C edits and undo, exact layer endpoints, cross-question list pairing, and unchanged experts. Replay older lists separately and verify stored reference outputs when available.",
    "rules": "Tests on 96 paired stems, ties omitted, both directions each at p<.025/131072, positive net in all four blocks of 24 separately for every wording. Two upstream perpendicular controls for each pulse. Two MLP write rotations on product interventions and two terminal hidden rotations on direct repairs. Both absolute C-row rotations for S. Match rotation cosine and length within .05 per worker and ending. BF16 increment transfer relative norm <=.05 per worker, ending and selected channels. Require 453 calibration and baseline eligibility. Product tests use input rotations only. Order-averaged contrasts use upstream rotations and absolute rival, plus row rotations for S. No pooled-wording tests. Descriptive intervals resample 96 stems including their four wordings together.",
}


@lru_cache(maxsize=1)
def history():
    five, six, mid = map(set, old.history())
    for pair in old.pairs():
        for w in pair:
            five.update([frozenset(w[:-1]), frozenset(w[1:])])
            six.add(frozenset(w))
            mid.add(frozenset(w[1:5]))
    check(tuple(map(len, (five, six, mid))) == (38933, 21024, 2880), "history")
    return tuple(map(frozenset, (five, six, mid)))


@lru_cache(maxsize=1)
def pairs():
    five, six, mid = map(set, history())
    rng = random.Random(SEED)
    rows = []
    alphabet = "EFGHIJKLMNOPQRSTUVWXYZ"
    for _ in PANELS[:2]:
        markers = ["B", "D"]
        pool = [
            tuple(m) + abc
            for m in markers
            for abc in itertools.combinations(alphabet, 4 - len(m))
        ]
        rng.shuffle(pool)
        size = len(rows)
        for middle in pool:
            if frozenset(middle) in mid:
                continue
            v = rng.sample(middle, 4)
            if v[-1] in "BD":
                j = next(i for i, x in enumerate(v) if x not in "BD")
                v[j], v[-1] = v[-1], v[j]
            for start in rng.sample(alphabet, len(alphabet)):
                if start in v:
                    continue
                base = start + "".join(v)
                pair = [base + c for c in "AC"]
                f = {frozenset(q) for w in pair for q in (w[:-1], w[1:])}
                s = {frozenset(w) for w in pair}
                if f.isdisjoint(five) and s.isdisjoint(six):
                    rows.append(rng.sample(pair, 2))
                    mid.add(frozenset(v))
                    five.update(f)
                    six.update(s)
                    break
            if len(rows) == size + 96:
                break
        check(len(rows) == size + 96, "new backgrounds")
    return rows + old.pairs()[:96]


@lru_cache(maxsize=1)
def spec():
    ref = old.spec()
    check(
        ref == json.loads((ROOT / "pivot-beech-inputs.json").read_bytes()),
        "previous manifest",
    )
    return {
        "index": ref["index"],
        "block": 0,
        "plan": lab_plan.digest(PLAN),
        "previous": lab_plan.digest(ref),
        "pairs": lab_plan.digest(pairs()),
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
