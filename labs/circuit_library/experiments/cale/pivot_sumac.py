"""Channel-specific B modulation versus a role following the requested position."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_corners as prompts
from experiments.cale import pivot_fennel as old
from experiments.cale.causal_stats import check

ROOT = old.ROOT
SEED = 778569
FAMILY = 131072
GROUPS = ((223, 140), (75, 386), (138, 119))
GROUPING = (("NB", "ND"), ("BN", "BD"), ("DN", "DB"))
CODES = tuple(k for row in GROUPING for k in row)
LABELS = prompts.LABELS
FIELDS = ("B", "D", "gap", "strict", "margin")
DEST = ("ref", "U.plus", "U.minus")
SWAPS = ("gate", "up", "inputs", "output", "all")
MASKS = ("a", "b", "ab")
INTERVENE = (*MASKS, "ga", "ua", "gb", "ub", "holda", "holdb", "holdab")
ALTER = (*("off" + k for k in MASKS), *SWAPS)
EFFECTS = (
    *INTERVENE,
    "aAfter",
    "bAfter",
    "interact",
    "aMinusB",
    *(s + k for k in ("a", "b") for s in ("pref", "gateAfter", "upAfter", "product")),
    *ALTER,
    "offInteraction",
)
COMPARE = (
    "a",
    "b",
    "ab",
    "offa",
    "offb",
    "offab",
    "live",
    "value",
    "native_offa",
    "native_offb",
    "native_offab",
)
PAIRS = (
    ("ND", "NB"),
    ("BN", "DN"),
    ("BD", "DB"),
    ("ND", "BD"),
    ("DB", "NB"),
    ("BN", "BD"),
    ("DN", "DB"),
)
# Two controls for all pathway contrasts. Only the peer sets control a native edit.
ARMS = 2 + 2 * len(EFFECTS) + len(ALTER)
NCOMPARE = len(COMPARE) + 6
TAILS = 6 * (
    8 * len(CODES) * ARMS * len(FIELDS)
    + 2 * NCOMPARE * (8 * len(PAIRS) + 4 * len(CODES))
)
PLAN = {
    "study": 569,
    "prior": lab_plan.digest(old.PLAN),
    "seed": SEED,
    "channels": GROUPS,
    "pairs": GROUPING,
    "labels": LABELS,
    "swaps": SWAPS,
    "arms": EFFECTS,
    "comparisons": (COMPARE, PAIRS),
    "metrics": FIELDS,
    "family": FAMILY,
    "tests": TAILS,
    "569": "192 new sets, two 96-stem panels. N denotes a varying uppercase neutral E-Z. Present each middle four with NB, ND, BN, BD, DN, DB boundaries. Exclude prior unordered case-sensitive middles, first/last five, full six through 568, disclose case-fold overlap. Use one mixed-case interior with one A or C and 3 other letters per stem. Ask first and last using both 565 wordings. Full-vocabulary truth follows the actual requested endpoint. Keep B,D,D-B fixed. Require 565 baseline in each layout. No filtering.",
    "570": "Physically restore U to R in layer 38 head 5. Cross layer 39 shared intermediate 223 (a),140 (b) from R to native with native context and outer gate. Compute the four cells, both conditional effects, a minus b, interaction and blocking in destination. Require both 38 quarter-turn controls and both frozen peer pairs separately. Predict each lowers B in ND last. Do not infer additivity from a null interaction. Require signed losses removing actual columns singly and together before assigning weight dependence. Joint movement alone does not identify individual necessity.",
    "571": "Cross SiLU gate and up activations separately, recomputing the rounded product. Test gate vs up directly and each conditional on the other. Exchange the two true gate rows, up rows, both rows, output columns or all three at once. Also erase columns. Report native effects and loss of the path in edited source and destination. Predict the paired permutation preserves output up to rounding. Archive actual incoming and outgoing weights, restore from disk, verify hidden and vocabulary identity. Compare prior 565 pair of columns to current checkpoint. Use the 565 peer sets. Check aggregate edited parameter displacement ratio 0.95-1.05 for native peer claims, report all other mismatches. Measure transplant and loss responses under 38 rotations and peers separately.",
    "572": "Direct contrasts of B and D-B for layout pairs left minus right and last minus first on identical stems. Compare a,b,ab and column losses under both controls, native erasures under peers only, live and value under rotations only. A role-only account predicts suppression when D requested, release or reversal when B requested including BD and DB swaps. A B-specific account permits suppression even with B requested. Require direct contrasts and inspect cases with neutral requested. No specificity inference from absent tests.",
    "test": "No refits. Use 565 sign family against zero and two absolute controls with 0.025/131072 per one-sided test, net favorable per 24 stems, 10000 paired resamples and common signs across panels and wordings. Cue comparison uses both cues jointly. Require matched 38 geometry per worker, ending and prefix/final. Require both control families for common pathway verdict. Weight controls on live edits require matched displacement. Report incomplete gates.",
}


def history():
    five, six, middle = old.history()
    for a, b in old.pairs():
        five.update(frozenset(x) for x in (a[:5], a[1:], b[1:]))
        six.update(map(frozenset, (a, b)))
        middle.add(frozenset(a[1:5]))
    return five, six, middle


@lru_cache(maxsize=1)
def stems():
    five, six, middle = history()
    rng = random.Random(SEED)
    pool = [
        (a, b, c.lower())
        for a, b in itertools.combinations(old.LETTERS, 2)
        for c in old.LETTERS
        if c not in (a, b)
    ]
    rng.shuffle(pool)
    result = []
    for i in range(192):
        for j, x in enumerate(pool):
            core = (*x, "AC"[i % 2])
            m = frozenset(core)
            if m in middle or (m | set("BD")) in six:
                continue
            for neutral in rng.sample(old.LETTERS, len(old.LETTERS)):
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
        for bound in range(3):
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
        ref == json.loads((ROOT / "pivot-fennel-inputs.json").read_bytes())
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
