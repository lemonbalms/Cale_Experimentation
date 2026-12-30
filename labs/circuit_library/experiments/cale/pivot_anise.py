"""Input coordinates that write the channel pair, conditional on the requested endpoint."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_corners as prompts
from experiments.cale import pivot_sumac as old
from experiments.cale.causal_stats import check

ROOT = old.ROOT
SEED = 778573
FAMILY = 131072
GROUPS = old.GROUPS
GROUPING = old.GROUPING
CODES = old.CODES
LABELS = old.LABELS
LETTERS = old.old.LETTERS
FIELDS = ("B", "gap", "strict", "margin")
PARTS = {
    "ga": (0,),
    "ua": (1,),
    "gb": (2,),
    "ub": (3,),
    "a": (0, 1),
    "b": (2, 3),
    "span": (0, 1, 2, 3),
    "other": (0, 1, 2, 3),
}
OPS = ("add", "cut")
EXTRA = ("bypass", "through", "half", "cue", "prefa", "prefb")
COMPARE = ("a", "b", "span")
EFFECTS = tuple(op + "_" + k for op in OPS for k in (*PARTS, *EXTRA))
TAILS = 6 * (
    8 * 6 * 2 * len(EFFECTS) * len(FIELDS) + 4 * 6 * 2 * 2 * len(OPS) * len(COMPARE)
)
PLAN = {
    "study": 573,
    "prior": lab_plan.digest(old.PLAN),
    "seed": SEED,
    "channels": GROUPS,
    "labels": LABELS,
    "pairs": GROUPING,
    "parts": PARTS,
    "effects": EFFECTS,
    "fields": FIELDS,
    "compare": COMPARE,
    "tests": TAILS,
    "family": FAMILY,
    "573": "Two new panels of 96 case-sensitive sets disjoint through 572. Two lowercase internal distractors. Same six layouts, two cues and two wordings as 569. All items used. Seal full states. Freeze 12 lowest signed native margins per layout, cue, wording and panel including original errors before replay (break ties by stem). Report strict flips descriptively there and on all items. Never filter on edited scores.",
    "574": "Use the original 39 shared input x, after physically restoring U at 38.5. Left R, right R+U. W consists of 223 gate, up and 140 gate, up rows. Solve W d = mask * W (right-left) with minimum Euclidean length in FP64, before SiLU. Add d to left or remove d from right at 39 in BF16. Recompute all 512 channels and downstream logits with destination residual, routed, gain and outer gate. Compare four individual coordinates, two channel subtotals and span. For span also clamp the two products to the receiving side to identify bypass and full minus bypass through the pair. Compare signed effect with half of total shared-value change by subtracting half only in candidate arm. Report remainder after removing span. Require add, cut, through and both half tests for majority mediation in B when D requested.",
    "575": "Compare against plus/minus 90-degree block rotation in 2048 dimensions and separately two isometric maps to frozen peer row spaces via symmetric orthonormalization. Match physical post-round perturbation lengths by deterministic scalar bisection per item without scores. For each worker and endpoint require aggregate BF16 norm ratio 0.95-1.05 and abs cosine <=0.05 for rotations. Peer ratios same threshold, report cosines. Require 569 baseline and U geometry. Save and reload rows, exact re-evaluation of hidden states and full vocabulary at both endpoints. Test gate minus up for both channels. Record rounding leakage.",
    "576": "Use other question's four-coordinate change on the same string, unchanged magnitude, in same receiving context. Contrast own minus other directly for add and cut. Also last minus first on identical strings for both channel subtotals and span, B and D-B. No inference of generic routing or equality from missing significance. Use same 569 exact sign rule and 10000 bootstrap per 96, two wording and two panel intersection, both controls and 0.025/131072 one-sided across fixed family.",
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
    pool = [
        (a.lower(), b, c.lower())
        for a, c in itertools.combinations(LETTERS, 2)
        for b in LETTERS
        if b not in (a, c)
    ]
    rng.shuffle(pool)
    result = []
    for i in range(192):
        for j, x in enumerate(pool):
            core = (*x, "AC"[i % 2])
            m = frozenset(core)
            if m in middle or (m | set("BD")) in six:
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
        ref == json.loads((ROOT / "pivot-sumac-inputs.json").read_bytes())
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
