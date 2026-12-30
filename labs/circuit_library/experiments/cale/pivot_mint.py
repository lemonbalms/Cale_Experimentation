"""Preregister all-position edits of layer 38 readout blocks on new paired stems."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_basil as old
from experiments.cale.causal_stats import check

ROOT, PRIOR, FRAMES, PANELS = old.ROOT, old.PRIOR, old.FRAMES, old.PANELS
SEED = 871553
LETTERS = old.LETTERS
SITES = {"h5": 5, "h4": 4, "h6": 6, "drop": 5, "keep": 5}
# Keep a second, fixed linear null family for the full block.
BASE = {k: "h5" if k == "keep" else "ref" for k in SITES}
TURNS = ("plus", "minus")
MODES = (
    "ref",
    *(v for k in SITES for v in (k, *(k + "." + t for t in TURNS))),
    "matrix.plus",
    "matrix.minus",
)
ROUTES = ("live", "local", "P", "T", "PT", "joint")
METRICS = ("strict", "margin", "peer", "gap", "target", "partner")
PROBES = (*SITES, "matrix", "near")
# 16 frames, 2 ends for scores, one pair for each of 2 signals.
# Include the eight within-stem wording differences in effects.
FAMILY = 131072
TAILS = (16 + 8) * (2 * len(ROUTES) * len(METRICS) + 2) * len(PROBES) * 6
PLAN = {
    "index": 553,
    "seed": SEED,
    "sites": SITES,
    "bases": BASE,
    "modes": MODES,
    "routes": ROUTES,
    "metrics": METRICS,
    "panels": PANELS,
    "frames": FRAMES,
    "probes": PROBES,
    "family": FAMILY,
    "tails": TAILS,
    "553": "Fresh 549-style panels with one or both other-pair letters in the middle, balanced 6+6+12 per 24, disjoint unordered first five, middle four and six through 552. Report suffix overlap. Only copy Reply and report Answer, first and last. Same 414 direction and axis from 403 JB and JD for both pairs. Record word-final pair differences at the input to 39. Project each change onto the original P and T separately, one observation per stem. Predict negative T alignment change after removing 38 head 5 on last but weaker for first. Screen all 32 blocks at 36 and 38 by projecting the unrounded gated paired writes onto final P and T, include residual mismatch. Exploratory only. No use of the screen for selection in this study.",
    "554": "Physically zero the 2048x128 columns of head 5 across all positions. Repeat separately for 4 and 6. Use ordered signed quarter turns on realized projection output deltas, all tokens. Also test the 5 deletion vs two fixed rotated matrix displacements and vs absolute effects of the two neighboring deletions. Audit ratios 0.95 to 1.05 and abs cosine <=0.05 on both prefix and last by job and ending. Matrix test additionally requires matching Frobenius norm and angle. Neighbors compare same block size without norm claims. Require exact disk restore, native states and entire last vocabulary and native permutation checks. Recompute both feedforward layers and final attention. Compare last-position-only with full removal in live mode.",
    "555": "Hold original 39 writes and host fixed. Compare transplanting the paired difference along 414 P, stream 3 T or both from the edited model, keeping the other difference native. Also replay both with recalculated 39 MLP and original attention. Predict that head 5 deletion reduces native live ending-minus-partner gap but increases that gap for T and PT transplant, weakening the partner signal. Log strict winners separately. Test effects under both wordings and both cues plus report minus copy effects on the same stems. No selection on winners.",
    "556": "Compare deletion of the frozen BD-axis component from 5 versus native, and returning only that component to zero versus head-5 deletion. Require replicated opposite effects in BD last to claim partial rescue. Report AC and first separately, no equivalence or selectivity claims from missing effects. Use 549 baseline gates and one-sided exact paired sign tests on both signs versus zero and both absolute controls, p<0.025/131072 and positive net in each 24. Each contrast requires both panels per wording. Across-wording claim requires same sign in both. Resample whole stems 10000 times. Reserve all other splits for description.",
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
        k: list(itertools.combinations(LETTERS, 3 if k == "one" else 2))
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
                if first in m or prefix in five or not full.isdisjoint(six):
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
        ref == json.loads((ROOT / "pivot-basil-inputs.json").read_bytes()),
        "549 reference",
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
