"""Factorial cue transfer and a frozen two-vector library, on unseen stems."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_anise as old
from experiments.cale import pivot_corners as prompts
from experiments.cale.causal_stats import check

ROOT = old.ROOT
SEED = 778577
FAMILY = 131072
GROUPS = old.GROUPS
GROUPING = old.GROUPING[1:]
CODES = tuple(k for pair in GROUPING for k in pair)
LABELS = old.LABELS
LETTERS = old.LETTERS
FIELDS = old.FIELDS
OPS = ("add", "cut", "native")
CELLS = ("xx", "xy", "yx", "yy", "Dfirst", "Bfirst", "Dlast", "Blast", "libD", "libB")
ARMS = (*CELLS, "fixD", "fixB")
EFFECTS = (
    *CELLS,
    "dirX",
    "dirY",
    "lenX",
    "lenY",
    "interaction",
    "diag",
    "first",
    "last",
    "bank",
    "bypass",
    "through",
)
TAILS = 6 * 8 * 4 * len(OPS) * (len(EFFECTS) * 2 * len(FIELDS) + 2 * 2)
PLAN = {
    "study": 577,
    "prior": lab_plan.digest(old.PLAN),
    "seed": SEED,
    "channels": GROUPS,
    "codes": CODES,
    "labels": LABELS,
    "arms": ARMS,
    "effects": EFFECTS,
    "fields": FIELDS,
    "ops": OPS,
    "tests": TAILS,
    "family": FAMILY,
    "577": "192 entirely new stems, including no case-fold middle collisions through 576. Preserve pairing BN/BD and DN/DB. Same first and last cues and two wordings. No exclusions. Prepare donors solely from saved 573 states. Fix one unit direction per previous BD/DB string and cue on the four whitened coordinates. Freeze one 4-vector per letter D,B from unit normalized means pooled across wordings, cues and panels. Set shared length to median of all positive donor norms. Archive both vectors in FP64 and hash before intervention. No new examples, edited logits or test labels in the library.",
    "578": "x is the four-dimensional change when restoring 38 U on this cue. y uses opposite cue, same stimulus. Cross orientation x/y with length x/y. At 39 shared input add at R, cut from original, separately add at unedited original. Recompute all 512 with original residual, gain, routed and outer gate. Use touched minus untouched on add/native, reverse sign on cut. Compare xx-yx and xy-yy for direction, xx-xy and yx-yy for length, diagonal xx-yy, direction by length interaction. Test dirX and dirY also against zero and absolute values of both length contrasts. Strong reversal requires negative xx and xy, positive yx and yy, negative direction at both levels on D requested BD/DB for R addition. Never infer equivalence from a null.",
    "579": "Transfer prior Dfirst,Bfirst,Dlast,Blast directions from the same indexed independent stem in 573 with opposite wording, using the common frozen length. Compare D minus B at each prior cue. Require both same and opposite cue transfers to pass B reduction at both D placements before assigning cross-position reuse. Check B requested and neutral cases too. Apply libD and libB without target answer or target delta. Contrast D minus B and clamp 223/140 products to receiver in both library arms. Subtract this bypass contrast to estimate contribution through the pair. Require bank and through in R and native at both D placements for portable modulation. Report strict effects separately.",
    "580": "Same 573 gates and exact tests. Require signs over two panels, two wordings and both controls. BF16 round at recipient. For xx/yx and yy/xy match second motion to first after rounding. Match each fixed-length donor against libD. Compare every direction to two orthogonal rotations and two isometric peer controls from 573 with dose matching by scalar bisection. Require 0.95-1.05 physical norm ratios and rotation |cos|<=.05 per worker and endpoint. Require full native and R state and logit recovery on disk reload. Count disjoint tails against fixed 131072 family at 0.025 per direction. Report 10000 paired bootstrap intervals. No general instruction or answer selection claim without behavioral evidence.",
}


def history():
    five, six, middle = old.history()
    for panel in range(2):
        for bound in range(3):
            for row in old.words(panel, bound):
                for x in row:
                    five.update([frozenset(x[:5]), frozenset(x[1:])])
                    six.add(frozenset(x))
                    middle.add(frozenset(x[1:5]))
    return five, six, middle


@lru_cache(maxsize=1)
def stems():
    five, six, middle = history()
    rng = random.Random(SEED)
    upper = {frozenset(c.upper() for c in v) for v in middle}
    pool = [
        (a, b, c.lower())
        for a, b in itertools.combinations(LETTERS, 2)
        for c in LETTERS
        if c not in (a, b)
    ]
    rng.shuffle(pool)
    result = []
    for i in range(192):
        for j, x in enumerate(pool):
            core = (*x, "AC"[i % 2])
            m = frozenset(core)
            fold = frozenset(c.upper() for c in core)
            if fold in upper or (m | set("BD")) in six:
                continue
            for neutral in rng.sample(LETTERS, len(LETTERS)):
                if neutral in m or neutral.lower() in m:
                    continue
                ends = "BD" + neutral
                a = [m | {c} for c in ends]
                b = [m | set(z) for z in itertools.combinations(ends, 2)]
                if not five.isdisjoint(a) or not six.isdisjoint(b):
                    continue
                result.append(("".join(rng.sample(core, 4)), neutral))
                five.update(a)
                six.update(b)
                middle.add(m)
                upper.add(fold)
                pool.pop(j)
                break
            else:
                continue
            break
        check(len(result) == i + 1, "new middle")
    return result


def words(panel, bound):
    group = GROUPING[bound]
    return [
        [k[0].replace("N", neutral) + mid + k[1].replace("N", neutral) for k in group]
        for mid, neutral in stems()[panel * 96 : (panel + 1) * 96]
    ]


def encode(tok, job):
    result = []
    for panel in range(2):
        for bound in range(2):
            seq = [w for pair in words(panel, bound)[job::3] for w in pair]
            for label in LABELS:
                x = prompts.encode(tok, seq, label)
                check(
                    len(x) == 64
                    and all(
                        [j for j, (a, b) in enumerate(zip(u, v, strict=True)) if a != b]
                        == [55]
                        for u, v in zip(x[::2], x[1::2], strict=True)
                    ),
                    "paired",
                )
                result.append(x)
    return result


@lru_cache(maxsize=1)
def spec():
    ref = old.spec()
    check(
        ref == json.loads((ROOT / "pivot-anise-inputs.json").read_bytes())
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
