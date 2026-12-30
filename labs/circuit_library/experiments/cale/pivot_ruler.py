"""Test head 5 response to graded lengths, other endings and matched rotations."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_phrase as phrase
from experiments.cale import pivot_twin as prev
from experiments.cale.causal_stats import check

ROOT = prev.ROOT
SEED = 283567
PRIOR = "0e66ac02a31b8e1321a021dca70f93c9c0dd54dda5e78af64c06c96c7011b2e4"
PANELS = prev.PANELS + ("AC",)
FRAMES = phrase.FRAMES
FAMILY = 4096
SWEEP = {
    "zero": 0.0,
    "half": 0.5,
    "low": 0.75,
    "native": 1.0,
    "high": 1.25,
    "large": 1.5,
}
ARMS = (
    "native",
    "zero",
    "half",
    "low",
    "high",
    "large",
    "plus",
    "minus",
    "length",
    "direction",
    "both",
    "clip",
    "foreign",
    "fixed",
    "whole",
)
MODES = ("clean", "swap")
PLAN = {
    "seed": SEED,
    "prior": PRIOR,
    "panels": PANELS,
    "frames": FRAMES,
    "sweep": SWEEP,
    "arms": ARMS,
    "family": FAMILY,
    "inputs": "Three disjoint panels of 96 independent six-item paired lists, unseen stems and sets. JB and JD target panels. Independent AC lists provide lengths, never directions, using row pairing by draw order. Same frames and single-word checks as 402. Native eligibility for each panel and verb requires each wording, cue and ending >=80/96 strict wins, each of four 24-stem blocks >=17 and positive mean lead. Always report eligibility. AC contributes no additional target observations. No selection.",
    "treatment": "38.linear_attn.out_proj at last position, head 5 only. With current pair mean held fixed, multiply its signed half difference by each sweep value. Compare +/- half of a paired-coordinate quarter-turn of the signed half difference. Require equal achieved aggregate norm vs both half and large displacements and orthogonality to within .05 per frame after BF16. Also use cross-wording whole head, alternate half difference alone (both), length only and direction only. Clip the same stem's length ratio to [.5,1.5] and compare independent AC ratio with identical bounds, and constant .70 for Reply, 1/.70 for Answer. Scalar interventions have no donor identity once the number is fixed. Retain zero denominator as ratio 1, retain native difference for undefined direction. Log realized lengths. Rerun all downstream operations under both native assignment and within-pair exchange. Exact inversion, full native scores, permutation and prefix checks as 402. AC only requires native and restoration.",
    "outcomes": "J endpoint per panel, verb and wording. Loss = clean J minus partner margin less exchanged margin. Also measure loss in requested top-rival lead, clean J margin and clean requested lead. Keep partner separate. Primary tests on last and last minus first loss. For every endpoint and frame test each adjacent sweep increment, both gains vs both controls (half and large, oriented for the dose), a span, both signs for all. Require positive adjacent steps including zero, both controls at both extremes and last-specificity for a consistent dose effect in each cell. Zero is an algebra check, not independent evidence. Test departure from the line joining zero and native at half, low, high and large with +/- .05 logit equivalence tests. No linearity claim on failure.",
    "alternatives": "Orient native minus edit for Reply, edit minus native for Answer. Test each of length, direction, both, clip, foreign, fixed, whole. Test length vs direction, length vs both, both vs whole, clip vs foreign, clip vs fixed, plus interaction (both minus length minus direction). Test both signs, and equivalence to zero within .05 logits on those differences and interaction. Compare per-stem absolute deviations from the full both effect for length, clip, fixed and foreign. For a foreign substitute require positive last and specificity plus equivalence vs clip on both, and both panels eligible. Same for fixed without AC eligibility. Paired exact test for strict wins after each clean arm vs native both signs, both cues. Four 24-stem blocks positive and two 1.2M one-sided stratified bootstrap lower bounds above zero at .025/4096 for continuous contrasts. Do not infer accuracy from margins.",
    "next": "For each panel form a 128-vector from the unit-normalized mean of last-cue signed half differences (first ending minus second, per panel label, equal weighting of both verbs and wordings and 96 stems). For an independent parameter test use the JB and JD span, compare AC, and use the same axes on both panels, without refitting on new data. Data are synthetic head differences. Do not release weights.",
}


def history():
    seen, full = prev.prev.history()
    for x, y in prev.prev.pairs() + prev.pairs():
        seen.add(frozenset(x[:-1]))
        full.update(map(frozenset, (x, y)))
    check((len(seen), len(full)) == (25216, 4416), "previous pairs")
    return seen, full


def fresh(seed, seen, full):
    rng = random.Random(seed)
    out = []
    for panel in PANELS:
        pool = [
            t
            for t in itertools.combinations("ABCDEFGHIJKLMNOPQRSTUVWXYZ", 5)
            if set(t).isdisjoint(panel)
            and frozenset(t) not in seen
            and all(frozenset((*t, c)) not in full for c in panel)
        ]
        for t in rng.sample(pool, 96):
            stem = "".join(rng.sample(t, 5))
            pair = [stem + c for c in rng.sample(panel, 2)]
            seen.add(frozenset(stem))
            full.update(map(frozenset, pair))
            out.append(pair)
    return out


@lru_cache(maxsize=1)
def pairs():
    return fresh(SEED, *history())


def layout(rows, job, groups=3):
    check(job in (0, 1, 2) and groups > 0 and len(rows) == groups * 96, "layout")
    return [
        ([s for pair in rows[i * 96 + job : (i + 1) * 96 : 3] for s in pair], frame)
        for i in range(groups)
        for frame in FRAMES
    ]


def spec():
    return {
        "plan": lab_plan.digest(PLAN),
        "index": prev.spec()["index"],
        "prior": prev.spec(),
        "pairs": lab_plan.digest(pairs()),
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
