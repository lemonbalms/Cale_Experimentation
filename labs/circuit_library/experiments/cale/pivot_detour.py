"""Independent test of a frozen downstream path with two clamps on product 241."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_bypass as prev
from experiments.cale.causal_stats import check

ROOT = prev.ROOT
CHOICE = {"site": "attention38", "part": None}
SITE = prev.WRITES.index(CHOICE["site"])
PART = None if CHOICE["part"] is None else prev.PARTS.index(CHOICE["part"])
SEED = 282229
PANELS = prev.PANELS
FRAMES = prev.FRAMES
PINS = prev.PINS
SOURCES = ("head", "plus", "minus")
TARGETS = ("joint", "site") if PART is None else ("joint", "site", "part")
MODES = ("insert", "restore")
FAMILY = 4096
PLAN = {
    "prior": prev.spec(),
    "choice": CHOICE,
    "seed": SEED,
    "panels": PANELS,
    "frames": FRAMES,
    "pins": PINS,
    "sources": SOURCES,
    "targets": TARGETS,
    "modes": MODES,
    "budget": FAMILY,
    "subjects": "Use two new 96-stem panels after excluding prior five-letter sets, all 389 lists and all 390 pilot and reserved stem sets and six-letter combinations. Retain both wordings including their own first-item controls. Preserve the token positions and expert grid. Check 40 rotations and full undo. Score J and report partner separately. Both endpoints must reach 80 strict wins in 96 unedited prompts, 17 per 24-row block and positive mean lead per block.",
    "intervention": "Exchange post-gating head 5 at 38 on the final token. Clamp 241 before the last down projection to each original and head-altered scalar in turn, including for upstream controls. For each pin insert just the selected terminal write or selected MLP component into the original background, or restore it alone in the altered background. Also compare the four changed writes together with none changed. Keep the native addition order. Report all other single insertions and restorations without reselecting. Reproduce both natural states and restore clean exactly.",
    "controls": "Apply 392 paired rotations to the residual immediately following attention 38, then recompute all downstream operations. As a separate direction test, match the displacement in final residual space for each selected intervention, including the full four writes, at the entrance to the readout. Require source and readout geometry on every row including first cues. Both relative length error and absolute cosine <=.03 after BF16 rounding, and stationary changes reproduced exactly.",
    "criteria": "Require both requested lead and J minus partner to decrease on insertion or increase on restoration. Each signed effect must be positive and greater than both source controls with their respective backgrounds and both final-state controls. Require larger signed J-minus-partner effects on last versus first, both raw and after each control. For each pin, mode, source, metric, wording and panel require all four 24-row means and both 1.2M stratified bootstrap lower bounds positive with a one-sided .025/4096 threshold. Keep insertion and restoration separate. Test superiority over other writes on both scores separately. Report strict wins and paired exact one-sided tests of own losses or gains separately with the same threshold. Do not equate a score effect with reliable changes in accuracy.",
}


@lru_cache(maxsize=1)
def pairs():
    prior = prev.prev.prev
    s = prior.prev
    f = s.prev.prev.f
    _, seen = f.d.history()
    for row in f.d.pairs() + f.pairs() + s.prev.prev.pairs():
        seen.update(map(frozenset, row))
    reserved = s.pairs() + list(itertools.chain.from_iterable(prior.sets()))
    full = {frozenset(x) for row in reserved for x in row}
    seen.update(frozenset(x[:-1]) for x, y in reserved)
    check((len(seen), len(full)) == (23488, 960), "inventory")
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
    check((len(seen), len(full)) == (23680, 1344), "new inventory")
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
        "pairs": lab_plan.digest(pairs()),
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
