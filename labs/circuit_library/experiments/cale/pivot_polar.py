"""Distinguish length and direction from three factors at two readout sites."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_crossbar as prev
from experiments.cale.causal_stats import check

ROOT = prev.ROOT
SEED = 282683
PANELS, FRAMES = prev.PANELS, prev.FRAMES
PINS, MODES = prev.PINS, prev.MODES
PRIOR = "76500da2f1f08d1f1d48841ce6ad41675befb3821059c9138eb3a756f9f480a7"
SOURCES = (2, 4)
READERS = (1, 4)
PARTS = ("rms", "scale", "gate")
FAMILY = 4096
BAND = 0.05
PLAN = {
    "prior": PRIOR,
    "seed": SEED,
    "sources": SOURCES,
    "readers": READERS,
    "bits": PARTS,
    "family": FAMILY,
    "band": BAND,
    "subjects": "192 new disjoint stems beyond 24064 old stem sets and 2112 six-letter sets. Same 396 frames, orientation, panels, full vocabulary, native endpoints, both fixed products and undo checks. Analyze each wording, panel, pin and orientation separately on J. Require both endings and cues >=80 strict wins per 96, >=17 per 24 with positive mean lead in all blocks.",
    "length": "Take the final BF16 residual difference after changing only write 38 attention, holding the other writes and product fixed. Record norms and cosine before and after the four additions. At receivers 1 and 4, cross directions from streams 2 and 4 with their two observed lengths per row. Match the requested displacement length and direction to relative error and 1-cosine <=1e-5 at the actual FP32 addition, then apply the native BF16 normalization cast. Zero-length direction cannot be identified: withhold matched inference in that arm if any such row, do not filter. Unscaled arms must equal 396 transport. For the two matched transplants through reader 4 test two perpendicular final controls with the 396 algorithm at <=0.03 cosine and relative length error, reproducing stationary cases.",
    "prediction": "In each metric at both readers test a larger native effect for input 2 and a larger effect for direction 4 at length 2 than direction 2 at length 4. Together these imply the average length term exceeds the absolute average direction term. Require positive length effects at both directions as well. Test the reverse dominance (direction 2 at length 4 beats direction 4 at length 2) separately. Report both signs for matched direction differences at each length and assess two-sided equivalence via both one-sided tests within 0.05 logit, chosen as less than one typical 0.125 BF16 step at magnitudes 16 to 32. Non-significance is not equivalence.",
    "control": "At reader 4 require each matched transplant to move requested lead and J minus partner in the predicted orientation above zero and both rotations; require J minus partner effects stronger on last than first both before and after control subtraction. Separate strict paired exact signs for both matched interventions. Do not infer accuracy from margins.",
    "reader": "At each physical receiving slot 1 and 4, independently set RMS reciprocal, learned scale offset and realized sigmoid gate to the original values from slot 1 (bit 0) or 4 (bit 1). For each triple recompute its own baseline, and both native incoming changes. All other slots are fixed. Compare each factor entering first and last, oriented from slot 1 to 4 regardless of host. Test both signs for the whole triple and each factor. Test the prediction that a favorable gate change at both ends survives an opposing RMS change, with learned offset separate. Require exact native restoration. Do not conflate a factor swap with intervention on the gate generator.",
    "decision": "For each margin the four 24-row means and both 1.2M stratified one-sided bootstrap lower bounds must exceed zero at .025/4096 across the study. Use paired exact strict wins at the same threshold. No adaptive stream selection, no pooling repeated prompts. Report both factor and predictor failures.",
}


@lru_cache(maxsize=1)
def pairs():
    prior = prev.prev.prev.prev.prev.prev
    s = prior.prev
    f = s.prev.prev.f
    _, seen = f.d.history()
    for row in f.d.pairs() + f.pairs() + s.prev.prev.pairs():
        seen.update(map(frozenset, row))
    reserved = (
        prev.pairs()
        + prev.prev.pairs()
        + prev.prev.prev.pairs()
        + s.pairs()
        + list(itertools.chain.from_iterable(prior.sets()))
    )
    full = {frozenset(x) for row in reserved for x in row}
    seen.update(frozenset(x[:-1]) for x, y in reserved)
    check((len(seen), len(full)) == (24064, 2112), "inventory")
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
    check((len(seen), len(full)) == (24256, 2496), "new inventory")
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
