"""Factor the direct layer-38 write at the final mixer on 394 and held-out pairs."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_detour as prev
from experiments.cale.causal_stats import check

ROOT = prev.ROOT
SEED = 282391
PANELS, FRAMES = prev.PANELS, prev.FRAMES
PINS, MODES = prev.PINS, prev.MODES
FACTORS = ("value", "rms", "gate")
VARIABLE = (1, 2, 4)
WEIGHTS = {
    "hc_norm.weight": "f90b5e282032249564d8cc3da9da4636336facef7b6503bb6a834c7c8293bbf4",
    "input_mix_weight_down.weight": "f44ff7b7a0e7790ec4c6faa4db0dc2e823b09f3aa3247e46e5e7a2b8a7e34392",
    "input_mix_weight_up.weight": "0a9cb5d8e85a890f9b17913ea251b03308cc68ae30d624745686face0887b949",
}
PRIOR = "fff5c03587fe1665dd57baca12603046266fe222f3429babfdeae2df347434c6"
FAMILY = 4096
EDIT = ("zero", "double", "left", "right")
COHORTS = ("replay", "fresh")
PLAN = {
    "prior": PRIOR,
    "seed": SEED,
    "factors": FACTORS,
    "weights": WEIGHTS,
    "edits": EDIT,
    "family": FAMILY,
    "population": "Repeat both 394 panels first in the same jobs and compare all 8 original, changed, direct insert and direct restore endpoints under both clamps on every prompt. Include two further panels of 96 stems each, excluding the prior 23680 stem sets and 1344 complete lists. Same frames, J recipients, B/D counterparts, 40 layers with rotations, undo and no prefix changes. Require both endings to have >=80 strict wins per 96, >=17 and positive mean lead in each block of 24 on both cues per wording.",
    "path": "Repeat the 394 fixed direct attention38 intervention at original and altered 241. In each insertion or restoration transfer independently 1 raw four-stream residual, 2 four inverse root mean squares, 4 learned sigmoid gate. Hold trained RMS offsets fixed. Evaluate all eight subsets with BF16 casts at native stages. Restore and replay the original mixer and vocabulary exactly. Test value alone, both without its companions and as the last factor added. Also isolate each raw stream alone or omit it from value, holding RMS and gate fixed.",
    "hypothesis": "Predict the raw value carries the loss, with both single transfer and deletion from full exceeding each corresponding RMS and gate effect at their actual magnitudes, across both panels and phrasings, clamps, and directions. For value alone and full separately require oriented losses in requested lead and J minus counterpart above zero and above both post-mixer perpendicular rotations (392 algorithm, error and absolute cosine <=0.03 on every row with exact stationary scores). Require the same J minus counterpart contrasts stronger for last than first. Report a separate dominance test for value over the two remaining terms together, both entering first and entering last. Report the four streams descriptively, no post hoc choice.",
    "parameter": "In the final mixer replace the up projection on a copy by zero, double, and original plus or minus a paired orthogonal column rotation of equal Frobenius length (relative error and absolute cosine <=0.01 after rounding). Recompute origin, value and full scores. Restore original weights and scores exactly. Test whether zero weakens the value effect relative to native and both perpendicular parameter edits in both lead and J contrast. Report double, changed baseline strict wins and differential effects separately. Treat effects as conditional on the edited decoder, not as selective deletion of a stored fact.",
    "decision": "Apply 394 oriented tests separately to each cohort. For every margin require all four block means and both 1.2M stratified bootstrap lower tails positive at one-sided .025/4096, with 4096 bounding the combined test count across both cohorts. Test paired strict changes for full and value separately by exact signs with the same threshold. No pooling of repeated stems, directions or clamps. Preserve negative and discordant results.",
}


@lru_cache(maxsize=1)
def pairs():
    prior = prev.prev.prev.prev
    s = prior.prev
    f = s.prev.prev.f
    _, seen = f.d.history()
    for row in f.d.pairs() + f.pairs() + s.prev.prev.pairs():
        seen.update(map(frozenset, row))
    reserved = (
        prev.pairs() + s.pairs() + list(itertools.chain.from_iterable(prior.sets()))
    )
    full = {frozenset(x) for row in reserved for x in row}
    seen.update(frozenset(x[:-1]) for x, y in reserved)
    check((len(seen), len(full)) == (23680, 1344), "inventory")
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
    check((len(seen), len(full)) == (23872, 1728), "new inventory")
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
