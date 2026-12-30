"""Predict an unseen letter contrast from the two fixed ruler axes, before testing hinge."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_hinge as prev
from experiments.cale.causal_stats import check

ROOT = prev.ROOT
PRIOR = prev.PRIOR
SEED = 283859
PANELS = ("BD", "JE", "AC")
FRAMES = prev.FRAMES
FAMILY = prev.FAMILY
PLAN = {
    "prior": PRIOR,
    "seed": SEED,
    "panels": PANELS,
    "frame": FRAMES,
    "family": FAMILY,
    "hypothesis": "If 403 axes from JB and JD encode an additive letter contrast, normalize(axis_JD - axis_JB) and predict the B versus D component of head 5. No J appears as the last letter in the target. Never fit on BD, JE, AC or 404. Subject order follows each panel label. Independent JE tests whether effects persist on the shared training letter J without B or D as answers. AC provides the original nonoverlapping control. Both are disjoint from B,D at the selected position. New stems, no prior six-item sets.",
    "intervention": "Use the same W column block, all six treatments and both scopes from 404, but take the one-dimensional projection onto that predicted difference. No tuning or use of 404 outcomes. Use the 403 axes with unit norms exactly as published. Verify exact restoration using the independent block file. Record all score, energy, geometry and strict tests including losses with both signs as in 404. No claim of exact rank one after BF16 rounding.",
    "decision": "Use 404 per-panel eligibility, dosimetry, control superiority, clean margin and relative/absolute reproduction gates on both endings of BD in each of the four wordings. Require all eight for each claim and distinguish scopes. Letter contrast requires the primary removal effect greater than AC and JE on last and last-minus-first in each target cell. Pair independent panels by draw index. Test JE superiority separately in both signs on the two specified metrics in each scope. Non-target crossings remain descriptive. Do not interpret failure as proof of a null. Use 404's .025/8192 budget and same bootstrap and exact sign tests. No J-free claim for stems.",
}


@lru_cache(maxsize=1)
def pairs():
    seen, full = prev.prev.history()
    for x, y in prev.prev.pairs() + prev.pairs():
        seen.add(frozenset(x[:-1]))
        full.update(map(frozenset, (x, y)))
    check((len(seen), len(full)) == (25792, 5568), "prior inventory")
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
