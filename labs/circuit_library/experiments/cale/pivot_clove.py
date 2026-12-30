"""Identify the layer 36 source and localize opposition within the layer 38 projection."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_mint as old
from experiments.cale.causal_stats import check

ROOT, PRIOR, FRAMES, PANELS = old.ROOT, old.PRIOR, old.FRAMES, old.PANELS
SEED = 817557
LETTERS = old.LETTERS
ROUTES = (
    "pre38",
    "pre39",
    "preMLP",
    "fixedRouted",
    "fixedShared",
    "fixedGain",
    "live",
    "resetP",
    "P",
)
STAGES = {
    "mlp38": ("pre39", "pre38"),
    "attn39": ("preMLP", "pre39"),
    "mlp39": ("live", "preMLP"),
    "routed39": ("live", "fixedRouted"),
    "shared39": ("live", "fixedShared"),
    "gain39": ("live", "fixedGain"),
    "viaP": ("live", "resetP"),
}
TURNS = ("plus", "minus")
FIRST = ("ref", "h22", "h22.plus", "h22.minus", "h21", "h23")
CELLS = ("empty", "only", "rest")
BACKGROUND = {"": "ref", "off": "h22"}
# Row names denote an addition, with 0 or 1 indicating the other component.
EDGES = {
    "R0": ("empty", "rest"),
    "R1": ("only", "full"),
    "U0": ("empty", "only"),
    "U1": ("rest", "full"),
}
MODES = FIRST + tuple(
    prefix + k
    for prefix in BACKGROUND
    for k in (*CELLS, *(e + "." + d for e in EDGES for d in TURNS))
)
PROBES = ("h22", "near", *(bg + e for bg in BACKGROUND for e in EDGES))
DIFFS = {
    "joint": ("R1", "R0"),
    "offjoint": ("offR1", "offR0"),
    **{"cross" + k: ("off" + k, k) for k in EDGES},
}
FAMILY = 131072
TAILS = (
    16 * (len(PROBES) + len(DIFFS)) * (2 + 2 * (len(ROUTES) * 2 + len(STAGES) + 1)) * 6
)
PLAN = {
    "index": 557,
    "seed": SEED,
    "sites": [36, 22, 38, 5],
    "prior": lab_plan.digest(old.PLAN),
    "modes": MODES,
    "edges": EDGES,
    "probes": PROBES,
    "contrasts": DIFFS,
    "routes": ROUTES,
    "stage": STAGES,
    "family": FAMILY,
    "tails": TAILS,
    "557": "Use the two extreme 553 wordings and both cues. Four disjoint 96-stem panels, same balanced distractors per 24. One lowercase e-z in the middle four, no repeated letter ignoring case, both endpoints uppercase. Exclude history through 556 by case-sensitive unordered first five, middle four and complete six. Disclose suffix and folded-case overlap. Freeze the 403 axis U and 414 P. Hold out all rows. No screening on individual responses.",
    "558": "Physically zero the 36 output block 22, across all tokens. Compare the effect with 21 and 23 and with plus/minus ordered quarter turns of the realized output displacement. Recompute all later layers. Predict P alignment loss for both ending pairs on last. Test isolated paired P transfer on the native host with native paired T and native 39 writes. Test actual live versus restoring the original final P coordinate at input 39 then rerunning 39 on the edited prefix. Require live and viaP gap effects for P mediation. Track first, T, wins and original answer margin separately.",
    "559": "Cross 38 head 5 U and remainder R with 36.22 on and off. Empty, U only, R only and full are direct BF16 edits using the same blocks as 406. Test adding R at each level of U, and U at each level of R, against matched rotations of the actual output delta at each origin. Predict opposing signed live ending-minus-other logit gaps for BD last (negative R, positive U). Test joint by R1 minus R0, and off minus on for each edge using paired differences of the corresponding rotations. No additive inference from null interaction. Report AC, first and BF16 mismatch.",
    "560": "Read the same recipient freezing native final writes after 38 attention, 38 MLP or 39 attention. Compute live minus frozen 39 MLP, and separately live minus fixing routed vector, gated shared vector or gain to native in an otherwise updated 39. Test the prediction that a negative BD last R effect is already visible before 39 MLP versus one induced by its update. Require a signed difference of effects for a contribution, not removal of significance. Nonlinear overlapping contrasts. Check full restoration from disk, permutation of 40 layers and all vocabulary scores.",
    "tests": "Both signs against zero and each absolute control using exact paired sign tests with ties discarded. p<0.025/131072, net positive separately in each 24. 553 baseline gate and 0.95..1.05 norm, abs cos <=0.05 by worker, ending, prefix and final for each relevant rotation. Compare neighbors by equal parameter count only. Require both panels then both wordings for a general claim. Report 10000 paired bootstrap intervals, 96 stems, for each wording independently. Strict wins and gap for all routes, live margin and stage contrasts in gap, one P and T projection per pair.",
}


def history():
    five, six, middle = old.history()
    for a, b in old.pairs():
        five.update(frozenset(x) for x in (a[:5], a[1:], b[1:]))
        six.update(map(frozenset, (a, b)))
        middle.add(frozenset(a[1:5]))
    return five, six, middle


@lru_cache(maxsize=1)
def pairs():
    five, six, middle = history()
    pools = {
        k: [
            (*upper, low.lower())
            for upper in itertools.combinations(LETTERS, 2 if k == "one" else 1)
            for low in LETTERS
            if low not in upper
        ]
        for k in ("one", "AC", "BD")
    }
    rng = random.Random(SEED)
    for pool in pools.values():
        rng.shuffle(pool)
    rows = []
    for k in range(384):
        label = PANELS[k % 4][:2]
        others = "BD" if label == "AC" else "AC"
        part = k // 4 % 4
        distractor = others if part % 2 else others[part // 2]
        pool = pools[label if part % 2 else "one"]
        for i, triple in enumerate(pool):
            seq = (*triple, *distractor)
            m = frozenset(seq)
            if m in middle:
                continue
            for first in rng.sample(LETTERS, len(LETTERS)):
                prefix = m | {first}
                full = {prefix | {c} for c in label}
                if (
                    first in m
                    or first.lower() in m
                    or prefix in five
                    or not full.isdisjoint(six)
                ):
                    continue
                stem = first + "".join(rng.sample(seq, 4))
                rows.append([stem + c for c in rng.sample(label, 2)])
                five.add(prefix)
                six.update(full)
                pool.pop(i)
                break
            else:
                continue
            break
        check(len(rows) == k + 1, f"unused sets {k}")
    return [pair for j in range(4) for pair in rows[j::4]]


@lru_cache(maxsize=1)
def spec():
    ref = old.spec()
    check(
        ref == json.loads((ROOT / "pivot-mint-inputs.json").read_bytes()),
        "553 reference",
    )
    return {
        "index": ref["index"],
        "block": 0,
        "previous": lab_plan.digest(ref),
        "plan": lab_plan.digest(PLAN),
        "pairs": lab_plan.digest(pairs()),
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
