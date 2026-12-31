"""Lock joint stream, matched direction and upstream operand tests before scoring."""

import json
import random
import string
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_caraway as caraway
from experiments.cale import pivot_chervil as chervil
from experiments.cale import pivot_lovage as old
from experiments.cale.causal_stats import check

ROOT = old.ROOT
SEED = 778613
FAMILY = old.FAMILY
LABELS, CONTEXTS, CODES = old.LABELS, old.CONTEXTS, old.CODES
CUE, FAMILIES, AXIS, ARMS = old.CUE, old.FAMILIES, old.AXIS, old.ARMS
FIELDS, CUTOFF = old.FIELDS, old.CUTOFF
BITS = {"carry": 1, "content": 2, "gain": 4, "attention": 6}
STREAMS = {"1": 1, "2": 2, "3": 4, "4": 8, "14": 9, "23": 6}


# Stream bit 0 corresponds to stream 1. Full endpoints keep the old 0/7 names.
def state(mode, mask):
    return mode + ({0: "0", 15: "7"}.get(mask, "m" + str(mask)))


PAIRS = {"total": ("d7", "p0")}
COMBOS = {}
for mode in "pd":
    a, b = mode + "0", mode + "7"
    PAIRS[mode + "A"] = (b, a)
    for term, mask in STREAMS.items():
        PAIRS[mode + "Only" + term] = (state(mode, mask), a)
        PAIRS[mode + "Need" + term] = (b, state(mode, 15 - mask))
    # Four-corner contrasts with the complementary pair at source and destination.
    for s, t, rest in [(1, 8, 6), (2, 4, 9)]:
        for h in (0, rest):
            COMBOS[mode + ("Low" if not h else "High") + ("14" if s == 1 else "23")] = [
                state(mode, h | s | t),
                state(mode, h | s),
                state(mode, h | t),
                state(mode, h),
            ]


def upstream(i):
    return {0: "p0", 7: "p7"}.get(i, "u" + str(i))


for term, mask in BITS.items():
    PAIRS["put" + term] = (upstream(mask), "p0")
    PAIRS["drop" + term] = ("p7", upstream(7 - mask))

SCORES = sorted(
    {state(m, i) for m in "pd" for i in range(16)} - {"p0"}
    | {upstream(i) for i in range(1, 7)}
)
MATCH = tuple(m + op for m in "pd" for op in ("Only", "Need"))
TAILS = 24 * 2 * 6 * len(FIELDS) * (2 * (len(PAIRS) + len(COMBOS)) + len(MATCH))
PLAN = {
    "study": 613,
    "previous": lab_plan.digest(old.PLAN),
    "seed": SEED,
    "axis": AXIS,
    "arms": ARMS,
    "fields": FIELDS,
    "pairs": PAIRS,
    "four": COMBOS,
    "match": MATCH,
    "tails": TAILS,
    "613": "192 new six-letter stems, two panels, all six placements, same instructions and both cues as 609. Hold the native shared channel 140 product. Test negative D-N, P-N, D-H for the endpoint gap in every single-B cell. Compare all 16 subsets of the four post-gate products before the actual BF16 mean, on native and changed backgrounds. Test both directions for all singles and pairs 14,23. Require negative put and drop in all four comparisons and all cells. Majority requires every cell mean magnitude >=50% of direct, near-complete requires residual <=15% of direct in absolute value in each. Require negative totals and directs. Test absent and same as separate replications. Report true margins and strict wins separately.",
    "614": "Against the 1+4 joint change, compare the naturally complementary pair 2+3 and both signs of its readout displacement scaled to match the achieved BF16 length of 1+4, independently per input in 2048 space. Use squared length bisection without logits. If reference is zero leave the control zero, a nonzero reference without a usable control fails. Require aggregate length ratios .95 to 1.05 per shard and >=95% of inputs per cell within .95 to 1.05 for each sign. Test excess over each absolute control in addition to both rotations and peers. Four-corner gap interactions in both contexts, do not infer independence from failed sign tests. Descriptive small mean threshold abs <=10% of direct in every cell. No inference from pooled cells.",
    "615": "Resolve the original A difference before the L38 MLP as L37 carry + L38 linear attention output times its four gains. For each of eight actual BF16 operand combinations use only its projection relative to native A. Send through native M,T,L writes fixed to isolate the direct readout path. Compare carry, content, gain and joint attention (content+gain) inserted alone and held out from the full projection. Same five directions, contrast endpoint geometries independently. Require both negative effects beyond controls across all cells, majority at >=50% of pA magnitude each. Do not infer propagation through the other writes from these interventions.",
    "616": "On each single-B panel require at least ten strict losses under D and test descriptively whether restoring streams 14 instead of 23 regains more such losses, at least half, with no additional losses on baseline hits retained by D. Count overlaps, new losses, gains, unique stems, and recompute native runner-up rule of 612. Replicate independently on absent and equal panels. Include stem-clustered 95% intervals for gaps and recoveries.",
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
        for panel in old.old.old.old.old.stems()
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
        v == json.loads((ROOT / "pivot-lovage-inputs.json").read_bytes())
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
