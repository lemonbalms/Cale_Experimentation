"""Predeclare a clean layer-39 test. No head edits on any test row."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_atlas as prev
from experiments.cale.causal_stats import check

ROOT = prev.ROOT
SEED = 281797
FAMILIES = prev.FAMILIES
BANKS = ("natural", "unrelated", "induced", "control")
OPS = ("erase", "swap1", "swap2", "swap3")
PLAN = {
    "parent": prev.spec(),
    "dose": lab_plan.digest(prev.DOSE),
    "seed": SEED,
    "banks": BANKS,
    "operations": OPS,
    "question": "Do the same kinds of shared output directions influence the natural answer without editing the heads on any held-out prompt?",
    "data": "Reuse the 32 calibration stems only. Exclude every earlier four-letter list, five-letter prefix, and prior five-letter set including the preceding calibration, tests and screen. For each family choose 96 stems in each of two cohorts without reuse across families. Each quartet consists of the same ordered stem plus four permuted single endings. Score every case.",
    "fixed": "Use the same fixed expert grid, 64-row permutation control, native tokenization and weights. Rebuild the induced atlas on calibration prompts only. Check its hash across workers and against study 376.",
    "basis": "For each four-letter group build a three-dimensional orthonormal basis from the contrasts of its four natural shared output means. As unrelated control use the other family's natural basis. Repeat with the four induced unit directions and matched control directions from study 376. Report principal cosines. Decode the clean shared output by maximum dot product with centered unit templates after subtracting the family calibration mean. Ties fail.",
    "test": "Start at each clean layer 39 last-token shared expert vector. Subtract the projection of its difference from the training centroid or replace its three coordinates by those of the next recipient in each of three rotations. No test answer enters the removal. For unrelated and control apply the respective axis change scaled to the target displacement after rounding. Expose all doses and failures. Compare with replacing the complete shared vector. Restore the clean value and verify states and scores.",
    "metrics": "Decode accuracy versus 1/4 and matched control. For erasure use the decrease of the true letter logit relative to the mean of the other three, plus comparison against the matched control decrease. For swap measure donor logit relative to the two other non-answers after subtracting the same clean contrast. Require both raw and matched improvement averaged over rotations. Test full swap separately. Report ties, losses, gains and changes to the donor as first choice. No success claim from raw changes alone.",
    "gates": "96 stems per group and cohort, same per-letter eligibility and one-sided .025/512 stratified dual 1.2M lower bounds and four positive blocks. Each claim must pass all four groups. Decoding, removal, swap and raw full swap are separate. For each paired causal test withhold if any matched displacement differs by over 3 percent. If both displacements round to zero keep as zero. Do not drop or reselect.",
}


@lru_cache(maxsize=1)
def panels():
    seen, used = prev.inventory()
    for group in prev.panels():
        for q in group:
            seen.add(frozenset(q[0][:4]))
            used.update(map(frozenset, q))
    check((len(seen), len(used)) == (12693, 18880), "history")
    rng = random.Random(SEED)
    output = [prev.panels()[0], [], []]
    for ends in FAMILIES:
        pool = [
            t
            for t in itertools.combinations(prev.S.ABC, 4)
            if set(t).isdisjoint(ends)
            and frozenset(t) not in seen
            and all(frozenset((*t, c)) not in used for c in ends)
        ]
        rng.shuffle(pool)
        for i in range(192):
            t = pool.pop()
            stem = "".join(rng.sample(t, 4))
            q = [stem + c for c in rng.sample(ends, 4)]
            seen.add(frozenset(t))
            used.update(map(frozenset, q))
            output[1 + i // 96].append(q)
    return output


def assigned(job):
    return [i for i in range(480) if i < 96 or i % 3 == job]


def spec():
    return {
        "plan": lab_plan.digest(PLAN),
        "rows": lab_plan.digest(panels()),
        "index": prev.spec()["index"],
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
