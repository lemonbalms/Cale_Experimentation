"""Independent projection of a frozen residual contrast on two disjoint sets of streams."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_arrow as arrow
from experiments.cale import pivot_filament as prev
from experiments.cale.causal_stats import check

ROOT, PRIOR, PANELS, FRAMES = prev.ROOT, prev.PRIOR, prev.PANELS, prev.FRAMES
NATIVE, FULL, SENSES = prev.NATIVE, prev.FULL, prev.SENSES
SEED, FAMILY = 285893, 8192
CALIBRATION = "d8eaa92e65d82720f1048eb7d7f4874c6abb1734e3f13860f25bbc85db421aba"
DIRECTIONS = ("core", "side", "both", "axis")
PROBES = {k: (k, k + "_rest", k + "_back") for k in DIRECTIONS}
CONTROLS = (FULL, *DIRECTIONS, *(k + "_back" for k in DIRECTIONS))
ARMS = (
    NATIVE,
    FULL,
    *(k for name in DIRECTIONS for k in (name, name + "_rest")),
    *(k + "." + s for k in CONTROLS for s in SENSES),
)
PLAN = {
    "version": 418,
    "prior": PRIOR,
    "seed": SEED,
    "arms": ARMS,
    "frames": FRAMES,
    "panels": PANELS,
    "family": FAMILY,
    "calibration": CALIBRATION,
    **prev.prev.GATES,
    "question": "Does a single restricted direction on streams 0 and 2 jointly account for the earlier transfer and rescue on unseen lists? Can its complement on 1 and 3 alone do so? Use contrasts fit only on 414 copy Reply last. Never refit. Test the original full direction separately.",
    "axes": "Project peer minus recipient onto the one-dimensional restricted 0+2 direction, the one-dimensional 1+3 direction, their orthogonal sum of projections (rank two), or the original one-dimensional 8192 vector. Each restricted vector is independently normalized. Apply in float64 and cast once. Also transfer the complement of each projection and compare perpendicular turns around original and donor. Record realized geometry after casting. At 38/63 leave attention and gains fixed. Roll and restore through layer 39.",
    "sample": "96 pairs per panel disjoint from 414,415 and earlier inventory. In JE and AC start with B or D in alternation (12 per 24-stem block of each letter), exclude the other from the stem. Thus first questions ask for the very letters touched in 420 and last asks for other letters. Do not assume this is the same population as 415. Both endings, both cues, all four wordings.",
    "tests": "414 primary rules and descriptive gap loss. Add exact directional signs for core T over side T and both signs of both vs core and axis vs core, last. A joint localization requires core forward and rescue plus superiority over side. No equivalence from failed tests. 24*(5+9*4+8*27+5)=6288.",
}


def generate(seed, more=()):
    seen, full = arrow.ruler.history()
    a = prev.prev.prev.prev.prev
    prior = (
        arrow.ruler,
        arrow.hinge,
        arrow.chord,
        arrow.prev,
        arrow,
        a.prev.prev,
        a.prev,
        a,
        prev.prev.prev.prev,
        prev.prev.prev,
        prev.prev,
        prev,
        *more,
    )
    for module in prior:
        for x, y in module.pairs():
            seen.add(frozenset(x[:-1]))
            full.update(map(frozenset, (x, y)))
    check(
        len(seen) == 26368 + 288 * (8 + len(more))
        and len(full) == 6720 + 576 * (8 + len(more)),
        "exclusion inventory",
    )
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
        if panel == "BD":
            selected = rng.sample(pool, 96)
        else:
            selected = list(
                itertools.chain.from_iterable(
                    zip(
                        *(
                            rng.sample(
                                [t for t in pool if c in t and other not in t], 48
                            )
                            for c, other in ("BD", "DB")
                        ),
                        strict=True,
                    )
                )
            )
        for idx, t in enumerate(selected):
            prefix = "" if panel == "BD" else "BD"[idx % 2]
            rest = [x for x in t if x != prefix]
            stem = prefix + "".join(rng.sample(rest, len(rest)))
            pair = [stem + c for c in rng.sample(panel, 2)]
            seen.add(frozenset(stem))
            full.update(map(frozenset, pair))
            out.append(pair)
    return out


@lru_cache(maxsize=1)
def pairs():
    return generate(SEED)


@lru_cache(maxsize=1)
def spec():
    past = prev.spec()
    return {
        "plan": lab_plan.digest(PLAN),
        "prior": past,
        "index": past["index"],
        "pairs": lab_plan.digest(pairs()),
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
