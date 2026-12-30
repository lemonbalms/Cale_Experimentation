"""Distinguish incoming displacement from readout sensitivity for stream four."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_mixer as prev
from experiments.cale.causal_stats import check

ROOT = prev.ROOT
SEED = 282499
PANELS, FRAMES = prev.PANELS, prev.FRAMES
PINS, MODES = prev.PINS, prev.MODES
PRIOR = "82302ea351d0e1059862de4936666275db7934f38d99d203bb1d20d363414027"
TARGET = 3
EDITS = ("zero", "double", "left", "right")
FAMILY = 4096
PLAN = {
    "prior": PRIOR,
    "seed": SEED,
    "target": TARGET,
    "edits": EDITS,
    "family": FAMILY,
    "subjects": "New 192 disjoint pairs excluding the 23872 prior stem sets and 1728 full lists. Repeat the 395 two wordings, two last letters per pair, both cues, two product clamps and direct insertion and restoration. Test J separately. Same baseline gate per wording, cue and ending: 80/96 strict wins, 17 per block and positive mean lead in each block. Check native mixer, direct endpoints and undo.",
    "intervention": "At fixed origin RMS and learned gates, transplant raw stream i final displacement into stream j at the original j baseline before RMS, in FP32 with the ordinary BF16 normalization cast. Score all 16 source-reader combinations. Require each diagonal to reproduce the actual single swap. Record leave-one-out effects from value alone, and full and native value endpoints. No norm rescaling. Log displacement lengths. Test fourth stream against each rival alone and last, and against remaining three combined. No other stream selection.",
    "identification": "The incoming hypothesis predicts that fourth displacement has greater effect than each other displacement through every fixed reader. The readout hypothesis predicts that reader four sees a greater effect than each other reader on every fixed displacement. Also evaluate predeclared weaker comparisons at the natural fourth reader or fourth source only. Require both requested lead and J minus counterpart. Report inlet and reader separately. Quantify strength with raw L2 norms, without claiming directional specificity. For diagonal four require both metrics and last-minus-first J contrast positive and above both perpendicular controls at final readout (395 geometry, each error <=.03 and stationary exact).",
    "weights": "Change only final mixer up rows for stream four on a copy: zero, double or two orthogonal equal-step controls as in 395. Test whether zero weakens the diagonal effect relative to native and both controls in each metric. Check that the other streams keep their gates, and restore native scores. Keep alternate baselines separate.",
    "criteria": "For each panel, wording, pin and orientation require each signed margin positive in four 24-row blocks and at both 1.2M stratified bootstrap lower bounds (.025/4096 one sided). Use separate paired exact sign tests at this threshold for fourth-stream strict outcomes. Distinguish the diagonal, inlet, reader, combined rivals and weight tests. No post hoc changes to stream or pair selection.",
}


@lru_cache(maxsize=1)
def pairs():
    prior = prev.prev.prev.prev.prev
    s = prior.prev
    f = s.prev.prev.f
    _, seen = f.d.history()
    for row in f.d.pairs() + f.pairs() + s.prev.prev.pairs():
        seen.update(map(frozenset, row))
    reserved = (
        prev.pairs()
        + prev.prev.pairs()
        + s.pairs()
        + list(itertools.chain.from_iterable(prior.sets()))
    )
    full = {frozenset(x) for row in reserved for x in row}
    seen.update(frozenset(x[:-1]) for x, y in reserved)
    check((len(seen), len(full)) == (23872, 1728), "inventory")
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
    check((len(seen), len(full)) == (24064, 2112), "new inventory")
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
