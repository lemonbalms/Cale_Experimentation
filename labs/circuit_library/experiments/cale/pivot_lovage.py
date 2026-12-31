"""Trace the residual through grouped normalization, stream mixing and vocabulary rows."""

import json
import random
import string
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_caraway as caraway
from experiments.cale import pivot_chervil as chervil
from experiments.cale import pivot_clary as old
from experiments.cale.causal_stats import check

ROOT = old.ROOT
SEED = 778609
FAMILY = old.FAMILY
LABELS, CONTEXTS, CODES = old.LABELS, old.CONTEXTS, old.CODES
CUE, FAMILIES, AXIS, ARMS = old.CUE, old.FAMILIES, old.AXIS, old.ARMS
FIELDS = ("gap", "frozen", "margin", "strict")
CUTOFF = 2
FACTORS = {"value": 1, "rms": 2, "gate": 4}
STREAMS = tuple(str(n) for n in range(1, 5))
EXTRA = ("axis", "Brow")
PAIRS = {"total": ("d7", "p0")}
for mode in ("p", "d"):
    a, b = mode + "0", mode + "7"
    PAIRS[mode + "A"] = (b, a)
    for term, bit in FACTORS.items():
        PAIRS[mode + "Only" + term] = (mode + str(bit), a)
        PAIRS[mode + "Need" + term] = (b, mode + str(7 - bit))
    for term in [*("raw" + s for s in STREAMS), *("mix" + s for s in STREAMS), *EXTRA]:
        PAIRS[mode + "Only" + term] = (mode + "+" + term, a)
        PAIRS[mode + "Need" + term] = (
            mode + "1" if term.startswith("raw") else b,
            mode + "-" + term,
        )
SCORES = sorted({k for pair in PAIRS.values() for k in pair} - {"p0"})
TAILS = 24 * 2 * 2 * 6 * len(PAIRS) * len(FIELDS)
PLAN = {
    "study": 609,
    "seed": SEED,
    "previous": lab_plan.digest(old.PLAN),
    "axis": AXIS,
    "arms": ARMS,
    "fields": FIELDS,
    "pairs": PAIRS,
    "tails": TAILS,
    "cutoff": CUTOFF,
    "609": "Two new independent panels, same layouts and controls as 605. Clamp the native L39 shared product 140 throughout. N=original, P=change only A, H=change everything except A, D=all four writes changed. Require negative D-N, P-N and D-H endpoint gap in every single-B cell. Freeze the highest non-target token of N before changing anything, using the native top two token IDs. Test that contrast separately from the true best alternative. Score all interventions against the original target, ties never win.",
    "610": "Cross direct A on native (p, N to P) and changed (d, H to D) backgrounds in both directions. Reconstruct all eight combinations of value, inverse RMS, and final mixer gate from real endpoints. Switch one raw stream with RMS and gate fixed at source, comparing single and removal within the all-value change. Switch one whole stream product including its gate and normalization and compare it alone and removed within the full direct A effect. Preserve BF16 and verify exact detached mixer, pre-clamp product, native permutation, full logits and undo.",
    "611": "Project the 2048-vector readout shift onto the fixed B vocabulary weight row. Cross that component alone and removed after BF16 rounding. Separately switch just the input to the B output row and restore it in the otherwise changed output, recomputing winners over the entire vocabulary. Check the row interventions exactly. For each component require both negative insert and removal effects in both backgrounds across all single-B cells. Call majority only for negative whole effects and both changes at least 50 percent of each corresponding whole gap magnitude per cell. No selection on these results.",
    "612": "Among single-B strict baseline hits count losses under D by target B or X and margin <=2 vs >2. Separate new ties, unique new winners matching the original second ID, other winners and ties for second at baseline. Require in each panel at least 10 narrow and 10 wide B hits, 10 B losses with unique new winner and untied runner-up, higher narrow loss rate, at least 80 percent original second among such losses, and greater B than X loss rate. Report counts separately for P and H, same and absent controls and gains. This replication rule is descriptive, no pooled p-value from repeated prompts.",
    "checks": "Same eligibility and paired directional tests as 605. Per 96 stems both cues >=80 strict and each 24 >=17 with positive mean margin. Matched BF16 norm ratios 0.95 to 1.05, rotations abs cosine <=.05. Each direction vs zero and absolute controls with positive sign balance every quarter, exact sign test threshold .025/131072 for every tail. Matched bootstrap 10000. Require both panels, instructions, positions, placements, rotations and peers separately.",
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
        for panel in old.old.old.old.stems()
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
        v == json.loads((ROOT / "pivot-clary-inputs.json").read_bytes())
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
