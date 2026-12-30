"""Dissect three upstream writes and cross the factors of two shared channels."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_corners as prompts
from experiments.cale import pivot_dill as old
from experiments.cale.causal_stats import check

ROOT = old.ROOT
SEED = 778581
FAMILY = 131072
GROUPS = old.GROUPS
GROUPING = old.GROUPING
CODES = tuple(k for pair in GROUPING for k in pair)
LABELS = old.LABELS
LETTERS = old.LETTERS
FIELDS = old.FIELDS
WRITES = tuple(f"{j:03b}" for j in range(1, 8))
SWAPS = ("full", "own", "gate", "up", "both", "outer", "gain", "scale", "late")
DIFS = {
    "needA": ("111", "011"),
    "needM": ("111", "101"),
    "needT": ("111", "110"),
    "gateOnly": ("gate", "own"),
    "upOnly": ("up", "own"),
    "bothOnly": ("both", "own"),
    "extraGate": ("both", "up"),
    "extraUp": ("both", "gate"),
    "outerOnly": ("outer", "own"),
    "gainOnly": ("gain", "own"),
    "scaleOnly": ("scale", "own"),
    "lateOnly": ("late", "own"),
    "other": ("full", "own"),
}
EFFECTS = (*WRITES, *SWAPS, *DIFS)
ARMS = (*WRITES, *(k + code for k in SWAPS for code in "DB"))
TAILS = 6 * 8 * 4 * 2 * len(EFFECTS) * len(FIELDS)
SEAL = "3bdfdab0c5245b4b45c6006929c2d295808371e862e1849ce327170c59b0b8c9"
PLAN = {
    "study": 581,
    "prior": lab_plan.digest(old.PLAN),
    "seed": SEED,
    "channels": GROUPS,
    "codes": CODES,
    "labels": LABELS,
    "arms": ARMS,
    "effects": EFFECTS,
    "contrasts": DIFS,
    "fields": FIELDS,
    "tests": TAILS,
    "family": FAMILY,
    "library": SEAL,
    "581": "192 new stems, no repeated unordered case-folded interior through 580. BN/BD and DN/DB, two cues, two wordings, two independent panels. No exclusions. Repeat removal and restoration of 38 H5 component U. Seal actual native and removed terminal writes before scoring. Rebuild both 39 inputs exactly and verify full native vocabulary recovery.",
    "582": "A is post-attention residual 38, M MLP write 38 and T attention write 39 including gains. Cross native 1 and U-removed 0 at terminal position, retaining original addition order. Recompute hyper-connection to 39 shared expert. From 000 transplant only the four whitened coordinates of each change versus 000 at 39. Hold recipient outside shared expert native. Test 7 additions and full minus each leave-one-out. Require single, full and deletion in same direction for positive pathway evidence, both D placements. Also describe three exact Shapley contributions to projection onto full displacement, no causal attribution by share alone.",
    "583": "Use unchanged D/B bank from 577 at the live shared input. Compare D minus B for all channels and for just 223 and 140. Cross absolute post-SiLU gate and up factors for the two channels with those of opposite cue on identical string and wording under same bank signal. Keep other 510 host products fixed. Test unmodified pair versus opposite gate only, up only and both. Cross outer scalar, MLP gain, both scales or use other final background with host final change. Absolute factor swaps may change background. Retain pre-projection product differences. A switch needs negative own, positive swapped, positive direct difference in both D placements. Require also both vs complementary for extra conditional evidence. Check B and neutral placements and strict metrics separately.",
    "584": "Score 5 arms with BF16 matched dose on recipient, two rotations and two peer bases as 577. Match bank B to D, both independently per cue. All implicated endpoints require physical norm ratios 0.95 to 1.05 and rotation abs cosine at most .05 per worker. Repeat baseline and U checks, disjoint exact sign tests against both families in both panels and wordings, family 131072 at .025 per direction. 10000 paired bootstrap draws. Report failures including zero motion, ties, inactive paths and behavior separately.",
}


def history():
    five, six, middle = old.history()
    for panel in range(2):
        for bound in range(2):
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
        ref == json.loads((ROOT / "pivot-dill-inputs.json").read_bytes())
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
