"""Lock head 7 and separate the common and question-dependent components across lists."""

import json
import random
import string
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_tributary as old
from experiments.cale.causal_stats import check

ROOT, caraway, chervil = old.ROOT, old.caraway, old.chervil
CUE, variants, position = old.CUE, old.variants, old.position
FRAMES = (old.FRAMES[0], old.FRAMES[3])
LABELS = (old.LABELS[0], old.LABELS[3])
CODES = (*old.CODES, *old.CODES, ("UV", "VU"))
SEED = 778643
DRAWS, FAMILY, READS = old.DRAWS, old.FAMILY, old.READS
HOLDOUT = 24
CELLS = 56
HEADS = (7, 6)
DONORS = ("same", "reversed", "novel", "novelRev")
FACTORS = ("native", "mid", "flip", "plus", "cut", "minus")
# Positive and negative shifts about the receiver's native mid point.
SOURCES = ("home", *DONORS)
NAMES = (
    *FACTORS,
    "all",
    "omit",
    *(k + t + s for k in SOURCES for t in ("", "6", "R", "B") for s in ("P", "N")),
)
LOCAL = ("erase", "reverse", "bare", "common", "mask", "reinsert")
CROSSES = ("identity", "novelOrder")
CONTRASTS = (*LOCAL, *SOURCES, *CROSSES)
BARS = ("raw", "within", "peer", "active")
TAILS = HOLDOUT * 2 * len(READS) * len(CONTRASTS) * len(BARS) * 2
PLAN = {
    "study": 643,
    "seed": SEED,
    "previous": lab_plan.digest(old.PLAN),
    "templates": FRAMES,
    "placements": CODES,
    "heads": HEADS,
    "names": NAMES,
    "tails": TAILS,
    "contrasts": CONTRASTS,
    "family": FAMILY,
    "draws": DRAWS,
    "bars": BARS,
    "643": "Use the sealed 638 order, never refit. Generate two blocks of 96 independent twelve-letter sets, with disjoint six-letter list variants across stems and unseen in the earlier series. Recipient placements BX/XB, BB/XX and XY/YX. Donor lists replace all four middle letters. Keep ends, reverse them, or use two previously absent letters UV and VU. For equal ends reversing donor rows changes the shared letter, so never infer an order effect for that panel. Each block uses list/state and sequence/print, both cues. Audit every original including all donors. Pair all outcomes by stem.",
    "644": "Final position at layer 35, head 7 after its gate. C=(self+opposite)/2 and D=(self-opposite)/2 in FP64. Round once per recombination before the native BF16 projection. Keep all other heads and recipient gains fixed. Read C+D, C, C-D, D, zero, -D. Independently mask the exact columns and reload a private pack. Require exact projection of the original, zero-input equivalence and cancellation of swaps while masked. Retain the whole swap and whole swap except head 7. Require native replay, undo, permutation and causal prefix equality. Run the live and fixed 35 MLP readouts, with 36-39 live.",
    "645": "Additional transport at the recipient mid MLP input. Project signed donor half differences through the true columns and recipient gains. Use native minus mid as the home reference vector and match its rounded norm on each row for every plus and minus direction, including head 6 from the corresponding donor and rotations within and across streams. Check each worker by placement with ratio .95-1.05, paired cosine <=-.95 and absolute rotation cosine <=.05. Require home positive exactly native. Never equate a transported direction with an exact input replacement.",
    "646": "Score target minus rival, larger is better. Local differences are native-mid, mid-flip, plus-cut, mid-cut, native-cut, whole-except-7 minus whole. Transport is positive minus negative per source. Identity contrasts are same minus reversed and novel minus novelRev, each divided by two. Report all raw signs, then both signs beyond absolute within rotation, max with matched 6, and max also with between. For local contrasts use the larger absolute one-sided home control shift from mid. Geometry gates apply to matched tests. Require both recipient cues, and both donor cues actually used, >=80/96 sole wins, each quarter >=17/24 with positive mean margin. Exact one-sided sign tail excluding ties below .025/524288, all quarter signs net positive and positive mean after penalty. No exclusions.",
    "647": "Primary BX/XB all 16 cells live. An ordered local effect requires erase and reverse positive beyond peer. Whole swap recovery additionally requires reinsert. Mask necessity requires mask positive too. Signed direction without common requires bare positive. Content transport requires positive same, negative reversed and positive identity all beyond peer. A cue shared across new letters requires positive same, reversed, novel and novelRev beyond peer. Report active controls separately. Require replication on all 16 XY/YX to generalize beyond B, keep BB/XX descriptive. Bootstrap 10000 times within blocks using the same stem for all variants. Record original, changed, lost, gained, tied and exactly those recovered on restoration. No rate claims from few reversals. C and D are pair constructs, not presumed model registers.",
}


def indices(i):
    check(0 <= i < CELLS, "row")
    if i < HOLDOUT:
        return i // 12, i // 4 % 3, i // 2 % 2, i % 2
    j = i - HOLDOUT
    return j // 16, 3 + j // 4 % 4, j // 2 % 2, j % 2


def donor(i, novel=False):
    b, c, w, q = indices(i)
    check(c < 3, "recipient")
    return HOLDOUT + 16 * b + 4 * (3 if novel else c) + 2 * w + q


def layouts(s):
    check(len(s) == len(set(s)) == 12 and "B" not in s, "twelve distinct letters")
    m, x, b, u = s[:4], s[4:6], s[6:10], s[10:]
    return (*variants(m + x), *variants(b + x), variants(b + u)[2])


@lru_cache(maxsize=1)
def stems():
    _, six, _ = chervil.history()
    for a in range(2):
        for b in range(2):
            six.update(frozenset(x) for pair in chervil.words(a, b) for x in pair)
    for i in range(0, 24, 6):
        six.update(frozenset(x) for pair in caraway.words(i) for x in pair)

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
        w = "".join(rng.sample(string.ascii_uppercase[4:], 12))
        fresh = {frozenset(x) for pair in layouts(w) for x in pair}
        if len(fresh) == 9 and seen.isdisjoint(fresh):
            out.append(w)
            seen.update(fresh)
            if len(out) == 192:
                return out
    raise RuntimeError("not enough disjoint sets")


@lru_cache(maxsize=CELLS)
def words(i):
    block, c, _, _ = indices(i)
    return [layouts(s)[c] for s in stems()[96 * block : 96 * (block + 1)]]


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
    v = old.spec()
    check(
        v == json.loads((ROOT / "pivot-tributary-inputs.json").read_bytes())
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
