"""Exchange two learned write gains at layer 38, tracing both input streams."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_polar as prev
from experiments.cale.causal_stats import check

ROOT = prev.ROOT
SEED = 282799
PANELS, FRAMES = prev.PANELS, prev.FRAMES
PINS, MODES = prev.PINS, prev.MODES
PRIOR = "70d0cf32fadac0f1c114f25089faf5e2add7b2c6df948aa41020af637aab1a50"
WEIGHT = "25ccf233c3710aaea2ce838082dd36251f00c6b1b27e1bce0da5bfd08a42de9c"
SOURCES = (2, 4)
READERS = (1, 4)
EDITS = ("native", "swap", "equal", "plus", "minus")
FAMILY = 4096
PLAN = {
    "prior": PRIOR,
    "parameter": WEIGHT,
    "seed": SEED,
    "sources": SOURCES,
    "readers": READERS,
    "edits": EDITS,
    "family": FAMILY,
    "subjects": "192 new disjoint pairs after 24256 prior stem sets and 2496 six-letter sets. Reuse both wordings, cues and panels, both product clamps and both orientations of the direct head-5 effect at 38. Analyze J last, use first to control J-minus-partner score. Require >=80/96 baseline wins, >=17 and positive mean lead per block of 24 for both endings and cues. Native head undo and replay must be exact.",
    "intervention": "At the last prompt position in layer 38 take the same native and head-5-altered attention outputs before the four gains. Reproduce all injection logits with the verified 4x8192 block injection matrix, using the original normed activation. Exchange rows 2 and 4, also set both to their midpoint or add/subtract a paired orthogonal column rotation of their difference at the swap dose. Length and absolute cosine deviations <=0.01 in the weight space. Require gains 1 and 3 unchanged, exact exchange, equal gains on the midpoint arm and full restoration. No other weight changes. Recompute each pair of attention writes then replay both with the same other three original or altered downstream writes in BF16.",
    "geometry": "For each edited pair compare stream 2 minus 4 displacement lengths before residual addition and after all four additions. Expect gain and length differences positive natively and negative after exchange, zero initial difference with the tied rows, and an exchange effect larger than on either orthogonal control. Distinguish divergence after additions with equal input writes. Report both cosine values.",
    "readout": "Read the realized final displacements from streams 2 and 4 through the same unedited reader at 1 and at 4 separately, on a common native background with RMS and gates fixed. Require a positive effect of each stream in each orientation, larger effect from 2 natively and 4 after exchange. Test the swap in 2-minus-4 against both orthogonal controls for both scores, and the amplification of the J-minus-partner change for last relative to first. Test equal-row residual gap equivalence in +/-0.05 logit as in 397, separately. No filtering by gain or score.",
    "direct": "Recompute the intact final mixer after changing the injection weights at each of the two endpoints. Record each altered baseline. Predict a stronger total direct head effect after swapping rows, compared with native and both orthogonal controls, on requested lead and J margin and last versus first J margin contrast. Test paired strict wins for both native and swapped head effects separately. Keep this distinct from the common-reader result.",
    "decision": "Use the four 24-subject block means and both one-sided stratified bootstrap lower bounds, each 1.2M draws at .025/4096. Every prespecified cell in each test family must pass. Use the same threshold for one-sided exact paired signs. Do not pool repeated subjects. No intact rerun of the other three downstream writes after a weight edit is claimed.",
}


@lru_cache(maxsize=1)
def pairs():
    prior = prev.prev.prev.prev.prev.prev.prev
    s = prior.prev
    f = s.prev.prev.f
    _, seen = f.d.history()
    for row in f.d.pairs() + f.pairs() + s.prev.prev.pairs():
        seen.update(map(frozenset, row))
    reserved = (
        prev.pairs()
        + prev.prev.pairs()
        + prev.prev.prev.pairs()
        + prev.prev.prev.prev.pairs()
        + s.pairs()
        + list(itertools.chain.from_iterable(prior.sets()))
    )
    full = {frozenset(x) for row in reserved for x in row}
    seen.update(frozenset(x[:-1]) for x, y in reserved)
    check((len(seen), len(full)) == (24256, 2496), "inventory")
    rng = random.Random(SEED)
    out = []
    for panel in PANELS:
        pool = [
            t
            for t in itertools.combinations(f.p.task.ABC, 5)
            if set(t).isdisjoint(panel)
            and frozenset(t) not in seen
            and all(frozenset((*t, c)) not in full for c in panel)
        ]
        for t in rng.sample(pool, 96):
            stem = "".join(rng.sample(t, 5))
            row = [stem + c for c in rng.sample(panel, 2)]
            seen.add(frozenset(stem))
            full.update(map(frozenset, row))
            out.append(row)
    check((len(seen), len(full)) == (24448, 2880), "new inventory")
    return out


def layout(job):
    check(job in (0, 1, 2), "worker")
    return [
        ([s for pair in pairs()[96 * i + job : 96 * (i + 1) : 3] for s in pair], frame)
        for i in range(2)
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
