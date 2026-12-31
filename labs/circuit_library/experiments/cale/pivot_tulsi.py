"""Lock a serial path through the L37 carry with real projection-weight controls."""

import json
import random
import string
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_caraway as caraway
from experiments.cale import pivot_chervil as chervil
from experiments.cale import pivot_hyssop as old
from experiments.cale.causal_stats import check

ROOT = old.ROOT
SEED = 778617
FAMILY = old.FAMILY
LABELS, CONTEXTS, CODES = old.LABELS, old.CONTEXTS, old.CODES
CUE, FAMILIES, AXIS, ARMS = old.CUE, old.FAMILIES, old.AXIS, old.ARMS
FIELDS, CUTOFF = old.FIELDS, old.CUTOFF
BITS = {"input": 1, "attention": 2, "routed": 4, "shared": 8, "gain": 16, "mlp": 28}
WEIGHTS = ("attention", "shared", "routed")
CUTS = ("remove", "plus", "minus")
MASKS = sorted({k for b in BITS.values() for k in (b, 31 - b)})
MATCH = tuple(m + op for m in "pd" for op in ("Only", "Need"))
PAIRS = {"total": ("d7", "p0")}
# State 7 of p is the donor carry alone. State 0 of d changes only attention 38.
for mode in "pd":
    a, b = mode + "0", mode + "7"
    PAIRS[mode + "A"] = (b, a)
    for code, other in (("14", "23"), ("23", "14")):
        PAIRS[mode + "Only" + code] = (mode + code, a)
        PAIRS[mode + "Need" + code] = (b, mode + other)

for name, bit in BITS.items():
    for op, a, b in [("put", "p0", f"u{bit}"), ("drop", f"u{31 - bit}", "p7")]:
        label = op + name
        PAIRS[label] = (b, a)
        PAIRS[label + "Only14"] = (label + "14", a)
        PAIRS[label + "Need14"] = (b, label + "23")

WEIGHT_TESTS = {
    term + kind: ("p7" if term == "cut" else f"u{BITS[kind]}")
    for kind in WEIGHTS
    for term in ("cut", "solo")
}
SCORES = sorted({s for v in PAIRS.values() for s in v} - {"p0"})
TAILS = 24 * 2 * 6 * len(FIELDS) * (len(PAIRS) * 2 + len(MATCH) + len(WEIGHT_TESTS))
PLAN = {
    "study": 617,
    "seed": SEED,
    "previous": lab_plan.digest(old.PLAN),
    "axis": AXIS,
    "arms": ARMS,
    "fields": FIELDS,
    "pairs": PAIRS,
    "bits": BITS,
    "tests": WEIGHT_TESTS,
    "cuts": CUTS,
    "match": MATCH,
    "tails": TAILS,
    "617": "Keep native writes after the L38 pre-MLP residual A fixed, including the L39 shared product. At A transport only the old projected component relative to the original, using donor carry from layer 37 alone (p0 to p7) or changing carry with the donor layer 38 attention write present (d0 to d7). Switch the post-gate products 1+4 or 2+3 independently in each contrast. Test four negative joint contrasts (insertion and removal, each background) and both negative carry contrasts plus d7-p0. Require the 613 rotations, peers and equal length readout controls. Require at least half the carry effect in every cell for a majority and absolute residual <=15% in each for near-complete coverage. Replicate separately for BX/XB, BB/XX and XY/YX. Never infer the whole model from this fixed path.",
    "618": "Reconstruct Y37=(input+attention)+(routed+shared)*gain at the last token in BF16. Input is Y36. Attention includes its gain. Shared includes its sigmoid gate. Use opposite question source for each component alone and omitted, and for the complete MLP write. Compare only their effect via the p path, holding attention 38 and every later write fixed. For each put and drop contrast also send through streams 1+4 alone or restore them. Require negative base contrasts separately. Require all six signs for serial support against rotations and peers, with both base effects >=50% of pA in every cell for majority. A positive contrast is an opposing contribution, not support.",
    "619": "For each L37 attention output projection, shared down projection and routed down bank, project away the span of the four 2048-wide blocks of the fixed direction. Edit real in-memory BF16 weights at fixed native operator inputs at both endpoints. Compare two signed equal-size orthogonal redirects of the removed component selected by deterministic rolled output coordinates only. Require Frobenius ratios .95 to 1.05, absolute edit cosine <=.05 and retained target projection norm <=.1 for deletion. Rerun native operators after exact weight restoration. Freeze routes, gains and all other writes. Use differences between two edited endpoints projected at the native origin. For cut use both edited Y37 carries with native attention 38. For solo use only this producer changed between cues with all other Y37 contributions native at the recipient. Require both native-minus-erased gap contrasts negative vs zero and absolute redirects, and serial support in 618. Separate change in projection from strict accuracy. No weight edits outside the replay process.",
    "620": "Recovery on the p7 carry-only loss set from p0. In each panel require >=10 lost strict hits and restoration of 1+4 (p23) to recover at least half, strictly more than 2+3 (p14), without losing another originally retained hit. Record overlap, new losses, same and absent separately. Track original runner under p7 as in 612. Bootstrap stems with all related inputs and fixed panel sizes. Do not use these descriptive counts to override a failed path contrast.",
    "checks": old.PLAN["checks"],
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
        frozenset(x)
        for panel in old.old.old.old.old.old.stems()
        for pair in panel
        for x in pair
    )
    six.update(frozenset(x) for w in old.stems() for pair in variants(w) for x in pair)
    six.update(
        frozenset(x) for w in old.old.stems() for pair in variants(w) for x in pair
    )
    six.update(
        frozenset(x) for w in old.old.old.stems() for pair in variants(w) for x in pair
    )
    six.update(
        frozenset(x)
        for w in old.old.old.old.stems()
        for pair in variants(w)
        for x in pair
    )
    six.update(
        frozenset(x)
        for w in old.old.old.old.old.stems()
        for pair in variants(w)
        for x in pair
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
        v == json.loads((ROOT / "pivot-hyssop-inputs.json").read_bytes())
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
