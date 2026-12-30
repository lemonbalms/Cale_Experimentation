"""Locate the opposing final write and distinguish routed output, weights and selection."""

import json
import random
import string
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_caraway as caraway
from experiments.cale import pivot_chervil as chervil
from experiments.cale import pivot_mace as old
from experiments.cale.causal_stats import check

ROOT = old.ROOT
SEED = 778605
FAMILY = old.FAMILY
LABELS, CONTEXTS, CODES = old.LABELS, old.CONTEXTS, old.CODES
CUE, FAMILIES, AXIS, ARMS = old.CUE, old.FAMILIES, old.AXIS, old.ARMS
BITS = {"A": 8, "M": 4, "T": 2, "L": 1}
VERTICES = tuple(f"{i:04b}" for i in range(16))
ROUTES = ("set", "weight", "output")
EXTRA = ("PA", "PM", "PT", "NT", *(f"{d}{r}" for d in (38, 39) for r in ROUTES))
SCORES = (*VERTICES[1:], *EXTRA)
FIELDS = ("gap", "target", "inside", "outside", "margin", "strict", "B")
PAIRS = {"total": ("1111", "0000")}
for code, bit in BITS.items():
    solo = f"{bit:04b}"
    held = f"{15 - bit:04b}"
    PAIRS["put" + code] = (solo, "0000")
    PAIRS["need" + code] = ("1111", held)
    if code != "L":
        early = "P" + code
        partner = {"A": "PM", "M": "PA", "T": "NT"}[code]
        PAIRS["flow" + code] = (early, "0000")
        PAIRS["stop" + code] = ("1111", partner)
        PAIRS["extra" + code] = (early, solo)
        PAIRS["missing" + code] = (held, partner)
for d in (38, 39):
    left = "1111"
    for key in ROUTES:
        tag = f"{d}{key}"
        PAIRS[tag] = (left, tag)
        left = tag
    PAIRS[f"{d}routed"] = ("1111", left)
TAILS = 24 * 2 * 2 * 6 * len(PAIRS) * len(FIELDS)
PLAN = {
    "study": 605,
    "seed": SEED,
    "prior": lab_plan.digest(old.PLAN),
    "axis": AXIS,
    "arms": ARMS,
    "fields": FIELDS,
    "pairs": PAIRS,
    "tails": TAILS,
    "bits": BITS,
    "605": "Hold the terminal shared channel 140 product at the original host on every intervention. Same direction and four BF16 matched controls as 601. New 192 disjoint stems, two panels, two instructions, six endpoint designs and two cues. Replicate a negative host-correct vs rival gap under full recomputation except 140. Cross all sixteen direct write combinations in native addition order. A=38 pre-MLP residual, M=38 MLP write, T=39 attention write, L=39 MLP write with fixed 140. Require both negative isolated and negative removal gap across every BX/XB cell for each supported direct source. Call majority only if both absolute means reach half the negative total in every cell. Test both signs. Do not assign mediated effects by summing independent terms.",
    "606": "With either A or M alone changed feed the mixed 38 output through layer 39 again. For T only and T held, cross the actual attention content and gain and rerun 39 MLP. Assess propagated put and removal, and their differences from direct effects with the other writes held. The P_A and P_M branches each hold one 38 operand at source, so they do not test A causing M by themselves. Verify undo, permutation, full logits, and the physical 140 clamp in every axis batch.",
    "607": "Test routed paths at 38 and 39 separately. Starting from the changed run restore the original expert IDs if the set differs and use the new router distribution restricted to them. Then restore original weights in original ID order. Then restore the original routed output, holding the changed shared contribution and stream gains. Recompute the rest of 39 after each 38 edit. Separate set (including any order change), weight (including reordering), output and full routed contrasts. Verify both router endpoints, track changes of order only, and never promote descriptive counts to a mechanism.",
    "608": "Measure target minus rival, target score, target minus best interior, target minus best outside the six input letters, true margin, strict win and target-oriented B. Compare top token identity and ties. Previous slices, gates and BF16 matching. Both cues >=80/96 strict and >=17/24 with mean true margin positive per quarter. Require rotations and two peers independently with norm ratios .95-1.05 and rotation cosine magnitude <=.05. Exact one-sided sign tests both signs vs zero and both absolute controls, alpha .025/131072, positive vote balance in all quarters. Paired bootstrap with 10000 draws. No pooling across wording or panel to rescue failed cells. Analyze same and absent separately.",
}
indices, position, variants = old.indices, old.position, old.variants


@lru_cache(maxsize=1)
def stems():
    _, six, _ = chervil.history()
    for a in range(2):
        for b in range(2):
            six.update(frozenset(x) for pair in chervil.words(a, b) for x in pair)
    for i in range(0, 24, 6):
        six.update(frozenset(x) for pair in caraway.words(i) for x in pair)
    six.update(
        frozenset(x) for panel in old.old.old.stems() for pair in panel for x in pair
    )
    six.update(frozenset(x) for w in old.stems() for pair in variants(w) for x in pair)
    six.update(
        frozenset(x) for w in old.old.stems() for pair in variants(w) for x in pair
    )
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


def words(i):
    panel, c, _, _ = indices(i)
    return [variants(w)[c] for w in stems()[96 * panel : 96 * (panel + 1)]]


def rival(i):
    _, k, _, cue = indices(i)
    return [
        [
            (w[5 * (1 - cue)] if k != 1 else (x[4] if z == 0 else "B"))
            for z, w in enumerate(row)
        ]
        for row, x in zip(
            words(i), stems()[96 * (i // 12) : 96 * (i // 12 + 1)], strict=True
        )
    ]


def encode(tok, job):
    task = caraway.prompts.prev.prev.prev.p.task.encode
    out = []
    for i in range(24):
        cue, token = CUE[position(i)]
        template = ((caraway.TEMPLATES[i // 2 % 2], (cue, "last")),)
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
    return out


@lru_cache(maxsize=1)
def spec():
    v = old.spec()
    check(
        v == json.loads((ROOT / "pivot-mace-inputs.json").read_bytes())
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
