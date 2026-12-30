"""Freeze discovery-only ranking and two held-out panels per answer pair."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_cumin as old
from experiments.cale.causal_stats import check

ROOT, PRIOR, FRAMES, PANELS = old.ROOT, old.PRIOR, old.FRAMES, old.PANELS
LETTERS = old.LETTERS

SEED = 631565
FAMILY = 131072
SIZES = (1, 2, 4, 8, 16, 32)
EDGES = {"U1": "rest", "R1": "only"}
ENDS = ("ref", "rest", "only")
MODES = (*ENDS, *(e + "." + s for e in EDGES for s in ("plus", "minus")))
METRICS = ("gap", "target", "partner", "strict", "margin")
EFFECTS = (
    "insert",
    "block",
    "delete",
    "natural",
    "peerInsert",
    "peerBlock",
    "peerDelete",
    "peerNatural",
)
HALF = ("insert", "block", "delete")
TAILS = (
    16
    * 2
    * 2
    * 6
    * (2 * len(METRICS) + len(SIZES) * (len(METRICS) * len(EFFECTS) + 2 * len(HALF)))
)
PLAN = {
    "index": 565,
    "seed": SEED,
    "prior": lab_plan.digest(old.PLAN),
    "sizes": SIZES,
    "edges": EDGES,
    "modes": MODES,
    "effects": EFFECTS,
    "metrics": METRICS,
    "half": HALF,
    "family": FAMILY,
    "tails": TAILS,
    "565": "Two discovery batches per worker replay the 561 BD1 last cue, copy and report. Match original, U1 and R1 source scores and value11 endpoints. Rank 512 channels by mean suppression of B on D rows only across both wordings, changing one shared intermediate at a time from rest to native in the native host with its native outer gate. Break ties by smaller ID. Freeze rank before opening held-out scores. Controls are two disjoint sets outside the top 32 greedily matched per column by norm then ID. Test aggregate Frobenius ratios within 5 percent. Report actual intervention sizes.",
    "566": "Run two new 96-pair panels each for AC and BD with copy and report and both cues, 561 eligibility and no filtering. Exclude case-sensitive unordered middle four, first and last five, complete six through 564. Report folded overlap. Use original 38 head 5 and actual U-only and R-only weights. Require replay and native permutation and full-vocabulary recovery. Verify the total live and native-host V changes against both 38 rotations. Predict D last U1 suppresses B, R1 increases B, with opposite gap change. B last test the partner D separately.",
    "567": "For every prefix, freeze the native H and G. Source V uses the source intermediate. Insert the selected target values into source, or hold them at source in target and measure the loss relative to full target. Compare to both signs of a quarter turn of the exact shared-output change at the same starting V, matched on size and orthogonality within 5 percent after BF16, and separately to both peer sets. Require direct evidence for both introduction and removal. Report remaining effects. Test transfer beyond half the whole shared effect by subtracting half the same whole from the oriented candidate before comparing to zero and absolute rotation effects. Do not infer a global minimum.",
    "568": "Temporarily erase the actual selected columns from layer 39 shared down projection, both source and target. Test loss of V effect and native minus erased response separately against two directional controls and two peer sets. Rotation controls apply the same signed orthogonal transformation to the removed write at both endpoints. Reload from disk, verify projection, final hidden and vocabulary identity. Require deletion loss to attribute dependence on those weights, test 50 percent separately. Report first cue and AC effects and all strict wins, do not infer changed decisions from logits.",
    "stats": "Use 561 exact tests against zero and each absolute control in both directions, net favorable per 24 and p<0.025/131072. Paired 10000 bootstraps. Require both panels and both instructions. For D last U1 report smallest tested prefix meeting the insertion, block, deletion tests for B and gap vs both control designs with matching and the three half tests. Other outcomes reported separately. 561 matching applied per worker, end and intervention arm. Require 38 match and eligible native for each edge. No reranking on test.",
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
            ending = {m | {ch} for ch in label}
            if m in middle or not ending.isdisjoint(five):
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
                five.update(ending)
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
        ref == json.loads((ROOT / "pivot-cumin-inputs.json").read_bytes()),
        "561 reference",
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
