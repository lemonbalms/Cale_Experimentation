"""Isolate query, sigmoid gate, key and value at a fixed head on fresh lists."""

import json
import random
import string
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_estuary as last
from experiments.cale.causal_stats import check

old = last.old
ROOT, caraway, chervil = last.ROOT, last.caraway, last.chervil
CUE, variants, position = last.CUE, last.variants, last.position
FRAMES, LABELS, CODES = last.FRAMES, last.LABELS, old.CODES
SEED = 778648
CELLS = 24
HOLDOUT = CELLS
HEADS, DRAWS, FAMILY, READS = last.HEADS, last.DRAWS, last.FAMILY, last.READS
BITS = {"Q": 1, "G": 2, "K": 4, "V": 8}
PARTS = tuple(BITS)
ACTIONS = (
    *(side + k for k in PARTS for side in ("put", "omit")),
    "offQ",
    "offG",
    "whole",
)
TESTS = ("raw", "within", "peer", "active")
TAILS = 24 * 2 * len(READS) * len(ACTIONS) * len(TESTS) * 2
NAMES = (
    "native",
    *(f"h{h}_{m}" for h in HEADS for m in range(1, 16)),
    *(f"h{h}_off{k}" for h in HEADS for k in ("Q", "G")),
    *(a + s for a in ACTIONS for s in ("R", "L", "B", "C", "matched")),
)


def arm(head, mask):
    return "native" if mask == 0 else f"h{head}_{mask}"


def contrast(head, act):
    if act == "whole":
        return "native", arm(head, 15)
    if act.startswith("off"):
        return "native", arm(head, act)
    bit = BITS[act[-1]]
    return (
        ("native", arm(head, bit))
        if act.startswith("put")
        else (arm(head, 15 ^ bit), arm(head, 15))
    )


PLAN = {
    "study": 648,
    "seed": SEED,
    "prior": lab_plan.digest(last.PLAN),
    "inputs": FRAMES,
    "heads": HEADS,
    "bits": BITS,
    "names": NAMES,
    "tests": TESTS,
    "tails": TAILS,
    "family": FAMILY,
    "draws": DRAWS,
    "reads": READS,
    "648": "New 192 stems excluding earlier sets and all 643 donor and recipient lists. Two blocks of 96, BX/XB primary, BB/XX and XY/YX separately, two original wordings, both questions. Lock head 7 and sibling 6 before scoring. No head selection from the new data.",
    "649": "Capture native layer 35 attention inputs and Q and gate halves before normalization or sigmoid at position 63, K and V at all 64 positions. Within each same-list question pair run all 16 recipient/donor combinations through the native attention implementation with the recipient indexer. Confirm original and all-donor post-gate head endpoints, unchanged prefix, shared KV groups and unhooked restoration. Transfer only one resulting post-gate head into the intact recipient, using original gains. Both 7 and 6. Separately zero each head's last-position Q or gate-logit rows in q_proj. Require explicit masked projections and exact restoration from private reloaded weights. Zero gate logit means sigmoid one half.",
    "650": "At 35 MLP input use the measured H7 change for each isolated insertion and omission, Q and G knockout and whole H7. Omit restores one factor in full H7 exchange. Match the actual rounded dose with two signed within rotations, two across rotations and the corresponding sibling change at equal length. Normalize sibling displacement around the corresponding H7 anchor. If the sibling displacement vanishes with nonzero reference, record the failure and withhold that control. Verify norm ratio .95-1.05 by worker and placement and absolute cosine of rotations <=.05. Keep true unscaled sibling scores. Recompute 35 MLP or freeze its write, recompute 36-39 in both. Require permutation, prefix and native logit restoration.",
    "651": "Positive means reduced target minus rival gap. Use native minus changed for put, off and whole. Use restored minus full for omit. On both signs test raw and margins beyond max absolute within rotation, then also max absolute scaled and unscaled sibling, then also across rotations. Both original cues must have >=80/96 strict wins, quarters >=17/24 and positive mean margin in each. Exact one-sided sign tail excluding ties below .025/524288, positive mean and net positive signs in all four quarters. Preserve all strict wins, ties, losses and gains. Compute exact four-factor Shapley values including all interaction orders as description only, require their sum equals the whole effect for each example.",
    "652": "Primary all 16 live BX/XB cells. Require whole and both insertion and omission positive beyond peer in every cell to locate a factor. For Q or G require the knockout too for row necessity. Stronger between-stream controls separately. Report BB/XX separately, require XY/YX replication to extend beyond B. Two blocks and 10000 paired resamples within blocks. Count same-item recovery when restoring each factor. Never promote Shapley values or isolated effects to a unique storage claim.",
}


def indices(i):
    check(0 <= i < CELLS, "row")
    return last.indices(i)


@lru_cache(maxsize=1)
def stems():
    _, six, _ = chervil.history()
    for a in range(2):
        for b in range(2):
            six.update(frozenset(x) for pair in chervil.words(a, b) for x in pair)
    for i in range(0, 24, 6):
        six.update(frozenset(x) for pair in caraway.words(i) for x in pair)

    six.update(
        frozenset(w) for s in last.stems() for pair in last.layouts(s) for w in pair
    )
    study = old
    for _ in range(12):
        six.update(
            frozenset(x) for w in study.stems() for pair in variants(w) for x in pair
        )
        study = study.old
    six.update(frozenset(x) for panel in study.stems() for pair in panel for x in pair)
    seen = {frozenset(c.upper() for c in word) for word in six}
    rng = random.Random(SEED)
    out = []
    for _ in range(200000):
        w = "".join(rng.sample(string.ascii_uppercase[4:], 6))
        fresh = {frozenset(x) for pair in variants(w) for x in pair}
        if len(fresh) == 4 and seen.isdisjoint(fresh):
            out.append(w)
            seen.update(fresh)
            if len(out) == 192:
                return out
    raise RuntimeError("not enough disjoint sets")


@lru_cache(maxsize=CELLS)
def words(i):
    block, c, _, _ = indices(i)
    return [variants(s)[c] for s in stems()[96 * block : 96 * (block + 1)]]


def rival(i):
    b, c, _, q = indices(i)
    return [
        [
            w[5 * (1 - q)] if c not in (1, 4) else ("B" if z else s[4])
            for z, w in enumerate(row)
        ]
        for row, s in zip(words(i), stems()[96 * b : 96 * (b + 1)], strict=True)
    ]


def encode(tok, job):
    task = caraway.prompts.prev.prev.prev.p.task.encode
    out = []
    for i in range(CELLS):
        cue, token = CUE[position(i)]
        template = ((FRAMES[indices(i)[2]], (cue, "last")),)
        ref = task(tok, "ABCDEF", template)[0]
        check(len(ref) == 64 and ref[23] == token, "cue")
        rows = []
        for pair in words(i)[job::3]:
            for w in pair:
                seq = task(tok, w, template)[0]
                expected = ref.copy()
                expected[40:56:3] = [ord(c) - 33 for c in w]
                check(seq == expected, "token alignment")
                rows.append(seq)
        check(len(rows) == 64, "coverage")
        out.append(rows)
    for i in range(0, CELLS, 2):
        for a, b in zip(out[i], out[i + 1], strict=True):
            check(
                [n for n, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
                == [23],
                "cue only",
            )
    return out


@lru_cache(maxsize=1)
def spec():
    v = last.spec()
    check(
        v == json.loads((ROOT / "pivot-estuary-inputs.json").read_bytes())
        and TAILS <= FAMILY,
        "prior design",
    )
    return {
        "index": v["index"],
        "previous": lab_plan.digest(v),
        "plan": lab_plan.digest(PLAN),
        "block": 0,
        "pairs": lab_plan.digest(stems()),
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
