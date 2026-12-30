"""Control the realized output of a BF16 weight edit without fitting to outcomes."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_chord as prev
from experiments.cale.causal_stats import check

ROOT = prev.ROOT
PRIOR = prev.PRIOR
SEED = 284023
PANELS, FRAMES, FAMILY = prev.PANELS, prev.FRAMES, prev.FAMILY
PLAN = {
    "prior": PRIOR,
    "seed": SEED,
    "panels": PANELS,
    "plan": prev.PLAN,
    "new question": "404: the same matrix displacement had poor realized matching where the signal was weak. Before reading study 405, freeze a fresh BD, JE and AC replication of the predicted single axis. Apply every 405 gate including absolute .05 error on norm ratio and normalized dot product after BF16 on every job, question, assignment and wording. Do not reinterpret either earlier gate. Test whether the same weight ablation is selective relative to a different control, at the output of the projection.",
    "design": "Keep native, remove, all, only and restore as true checkpoint block edits. For both control signs first compute the old fixed rotated weight outputs as in 405 and record their realized geometry. Separately use the actual native and removed projection outputs, after BF16 rounding, to define a token-local displacement d. Stably sort by absolute native output, pair adjacent coordinates and rotate d by +90 and -90 degrees within each pair, then invert the permutation and add to native and round to BF16. The order is fixed by native output alone. Compute each of these output controls for clean and swapped and all positions. Check identical prefix and restored logits. No line search, outcome inspection, strength adjustment, fitting, or rejection by dose. Each output rotation preserves pre-round norm and is orthogonal, pairing similar native magnitudes to reduce BF16 grid mismatch. These are activation controls, not a fixed learned matrix. Do not infer success of 405's weight controls. Record a fixed-order output rotation at the same inputs for a descriptive diagnostic of rounding versus ordering.",
    "statistics": "Use the 405 tests and sample sizes verbatim with the two scored controls changed as described. Matrix and post-rounding matched-geometry required. Additionally report dose success of both unscored control variants on identical prompts. This study does not distinguish all possible alternative circuits.",
}


@lru_cache(maxsize=1)
def pairs():
    seen, full = prev.prev.prev.history()
    for x, y in prev.prev.prev.pairs() + prev.prev.pairs() + prev.pairs():
        seen.add(frozenset(x[:-1]))
        full.update(map(frozenset, (x, y)))
    check((len(seen), len(full)) == (26080, 6144), "prior inventory")
    rng = random.Random(SEED)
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


def spec():
    return {
        "plan": lab_plan.digest(PLAN),
        "index": prev.spec()["index"],
        "prior": prev.spec(),
        "pairs": lab_plan.digest(pairs()),
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
