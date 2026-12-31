"""Pre-register the layer 36 source and head tests, doubling the recovery panel size."""

import json
import random
import string
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_caraway as caraway
from experiments.cale import pivot_chervil as chervil
from experiments.cale import pivot_tulsi as old
from experiments.cale.causal_stats import check

ROOT = old.ROOT
SEED = 778621
FAMILY = 524288
LABELS, CONTEXTS, CODES = old.LABELS, old.CONTEXTS, old.CODES
CUE, FAMILIES, AXIS, ARMS = old.CUE, old.FAMILIES, old.AXIS, old.ARMS
FIELDS, CUTOFF = old.FIELDS, old.CUTOFF

BLOCKS = 4
PANELS = ((1, 2), (3, 4))
HEADS = {"h21": 32, "h22": 33, "h23": 34}
BITS = {**old.BITS, "carry": 31, **HEADS}
OMIT = {
    **{k: 31 - v for k, v in old.BITS.items()},
    "carry": 60,
    **{k: v + 10 for k, v in HEADS.items()},
}
WEIGHTS = (*old.WEIGHTS, "h22")
CUTS, MATCH = old.CUTS, old.MATCH
MASKS = sorted(set(BITS.values()) | set(OMIT.values()))
PAIRS = {k: v for k, v in old.PAIRS.items() if not k.startswith(("put", "drop"))}
for name, bit in BITS.items():
    end = "p7" if name == "carry" else "u31"
    for op, a, b in [("put", "p0", f"u{bit}"), ("drop", f"u{OMIT[name]}", end)]:
        label = op + name
        PAIRS[label] = (b, a)
        PAIRS[label + "Only14"] = (label + "14", a)
        PAIRS[label + "Need14"] = (b, label + "23")
WEIGHT_TESTS = {
    term + kind: ("u31" if term == "cut" else f"u{BITS[kind]}")
    for kind in WEIGHTS
    for term in ("cut", "solo")
}
NEIGHBORS = ("puth22", "droph22")
SCORES = sorted({s for v in PAIRS.values() for s in v} - {"p0"})
TAILS = (
    48
    * 2
    * 6
    * len(FIELDS)
    * (len(PAIRS) * 2 + len(MATCH) + len(WEIGHT_TESTS) + len(NEIGHBORS))
)
PLAN = {
    "study": 621,
    "seed": SEED,
    "panels": PANELS,
    "previous": lab_plan.digest(old.PLAN),
    "axis": AXIS,
    "arms": ARMS,
    "fields": FIELDS,
    "pairs": PAIRS,
    "bits": BITS,
    "omit": OMIT,
    "tests": WEIGHT_TESTS,
    "cuts": CUTS,
    "match": MATCH,
    "neighbors": NEIGHBORS,
    "family": FAMILY,
    "tails": TAILS,
    "621": "Four disjoint blocks of 96 stems, grouped into two panels of 192 before seeing outputs. Repeat 617. Keep the 37 carry contrast p7 and recompute the 36 carry contrasts (u31 minus p0, p7 minus u60). The u states first substitute operands of Y36, then add recipient attention37 and MLP37 in the original order, then add recipient attention38. u60 restores only Y36 among donor Y37 writes. Always project at native A38 and hold all later writes. Test Y35 input, attention36, routed36, gated shared36, MLP gain and combined MLP36 by put and drop. Require the 617 path and carry, then all six negative contrasts through final 14 (including base, 14 alone and 14 restored, each by put and drop), beyond rotations and peers. Majority requires >=50% of parent put and drop magnitudes in every cell. Distinguish single-B, same and absent.",
    "622": "Substitute head columns 21,22,23 individually immediately before the layer 36 attention output projection at the final token, holding all other operands including the injection gain at the recipient for put or donor for drop. For specificity require negative head22 put and drop beyond each absolute neighbor and serial gates. Use zero-based indices.",
    "623": "Repeat projection removal and signed orthogonal redirects as in 619 on the three banks at 36 and separately the 128 attention columns of head 22 only. Compare edited endpoint differences for whole Y36 and that producer alone. For the solo head contrast, swap only that input block under the same edited projection at the two endpoints. Require matched edits, negative cut and solo tests, serial support and, for head 22, specificity. Verify exact restoration. No changes to stored weights.",
    "624": "Repeat 620 unchanged for p7 relative to p0 on two fixed panels. Require >=10 lost hits per panel, 14 recovers at least half and more than 23 with no new loss. Separately test recovery after swapping Y36 alone (u31) and Y35 alone (u1), restoring 14 via putcarry23 or putinput23 and 23 via putcarry14 or putinput14. Report overlap of the three loss sets. Bootstrap whole stems 10000 times stratified by block. No extra draws of new prompts.",
    "checks": "Require both original questions eligible, all four quarters with positive net signs, exact paired directional tests below .025/524288 against zero and both absolute controls in each block x placement x cue x wording, all 32 cells per context. Geometry, strict outcomes, ties, matched readout lengths and bootstrap protocol as in 617.",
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

    study = old
    for _ in range(6):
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
            if len(out) == 384:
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
    for i in range(48):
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
        v == json.loads((ROOT / "pivot-tulsi-inputs.json").read_bytes())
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
