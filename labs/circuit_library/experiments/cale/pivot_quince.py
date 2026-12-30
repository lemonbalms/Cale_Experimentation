"""Preregister paired readout paths and native decisions at fixed baseline margins."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_cocoa as old
from experiments.cale.causal_stats import check

ROOT, PRIOR, FRAMES = old.ROOT, old.PRIOR, old.FRAMES
PANELS, NULLS, MASKS = old.PANELS, old.NULLS, old.MASKS
ARMS, FULL, NATIVE = old.ARMS, old.FULL, old.NATIVE
SEED = 712529
COLUMNS = {"AC": 129, "BD": 116}
PATHS = ("scalar", "shared", "write", "skip", "joint")
GROUPS = ("0", "3", "03")
VARIANTS = ("actual", *NULLS)
CUTS = ("direct", "gate", "both")
STATES = ("full", *(k + g for g in GROUPS for k in CUTS))
EFFECTS = {"restore": ("full", "source")}
for group in GROUPS:
    for k in CUTS:
        EFFECTS[k + group] = ("full", k + group)
    EFFECTS["add_direct" + group] = ("gate" + group, "both" + group)
    EFFECTS["add_gate" + group] = ("direct" + group, "both" + group)
METRICS = ("fixed", "margin", "correct", "strict", "ending")
BANDS = ("all", "near", "far")
LIMIT = 2.0
FAMILY = 524288
TAILS = 32 * 2 * len(PATHS) * len(EFFECTS) * len(BANDS) * len(METRICS) * 6
PLAN = {
    "index": 529,
    "seed": SEED,
    "frames": FRAMES,
    "panels": PANELS,
    "columns": COLUMNS,
    "bands": BANDS,
    "limit": LIMIT,
    "masks": MASKS,
    "paths": PATHS,
    "variants": VARIANTS,
    "effects": EFFECTS,
    "metrics": METRICS,
    "family": FAMILY,
    "tails": TAILS,
    "529": "New 4x96 stem pairs excluding prior first five, middle four and six sets through 528. Record final five overlap. Measure native truth vs best alternative before edits. Near iff absolute native margin <=2 logits. Keep errors, ties and far items. Restore host from a layer 39 final token swap of streams 0,2,3, attention fixed. Compare one scalar on its original column, whole shared output with host gate, full MLP write, bypass residual and joint restoration. Compare joint with both partial rescues descriptively. First question and opposite ending as controls.",
    "530": "For each source-to-host displacement, omit its dot term in 0,3 or both by using q+e on the direct inverse scale, gate input or both. Hold end value fixed. Restore each term through both single-input and double-input routes. Require exact native full scores after undo. Compare the same interventions on positive and negative quarter turns. Check pooled length within 5% and absolute cosine <=.05 by ending, worker, combined and individual streams. Accept jointly zero streams only for unchanged skip stream 1.",
    "531": "Predict broad restoration (joint and skip) exceeds rotations on last-cue truth margin and wins. Test whether direct or gate term alone transmits a replicated change. Require both adding from the double cut and removing from full to have same sign. Report actual top IDs, tie-free wins, both truth margins, and oriented ending vs peer. Use per-ending paired tests within each band against zero and both absolute rotation effects, min 24 stems and net positive votes in every consecutive block of 24 original stems. p<.025/524288. Require same sign in four wordings and two panels plus 525 native eligibility. Fail small strata closed. Repeat across endings for pair-wide claims. Bootstrap means over 96 stems preserving all wordings and both endings. Never count repeated wordings as independent.",
    "532": "Numerical audit on old data only. Reconstruct the single largest FP64 squared error in each previously failed endpoint panel. Verify identity against 525. Compare both native rounded projections to incremental FP64, full FP64 and FP32. Follow differing coordinates to writes, inverse scales and readout. Patch only mismatches and restore. No selection or refitting on 529.",
}


def history():
    five, six, middle = old.history()
    for a, b in old.pairs():
        check(
            frozenset(a[:5]) not in five and frozenset(a[1:5]) not in middle,
            "525 overlap",
        )
        five.update(frozenset(x) for x in (a[:5], a[1:], b[1:]))
        six.update(map(frozenset, (a, b)))
        middle.add(frozenset(a[1:5]))
    return five, six, middle


@lru_cache(maxsize=1)
def pairs():
    five, six, middle = history()
    pool = list(itertools.combinations("EFGHIJKLMNOPQRSTUVWXYZ", 4))
    rng = random.Random(SEED)
    rng.shuffle(pool)
    rows = []
    for k in range(384):
        label = PANELS[k % 4][:2]
        while pool:
            seq = pool.pop()
            m = frozenset(seq)
            if m in middle:
                continue
            letters = "EFGHIJKLMNOPQRSTUVWXYZ"
            for first in rng.sample(letters, len(letters)):
                prefix = m | {first}
                full = {prefix | {c} for c in label}
                if first in m or prefix in five or not full.isdisjoint(six):
                    continue
                stem = first + "".join(rng.sample(seq, 4))
                rows.append([stem + c for c in rng.sample(label, 2)])
                five.add(prefix)
                six.update(full)
                break
            else:
                continue
            break
        check(len(rows) == k + 1, "unused lists")
    return [pair for j in range(4) for pair in rows[j::4]]


@lru_cache(maxsize=1)
def spec():
    ref = old.spec()
    check(
        ref == json.loads((ROOT / "pivot-cocoa-inputs.json").read_bytes()),
        "525 reference",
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
