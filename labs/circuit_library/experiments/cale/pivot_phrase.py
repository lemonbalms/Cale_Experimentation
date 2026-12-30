"""Factor the two words and match the actual gain change on disjoint lists."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_corners as anchor
from experiments.cale import pivot_valve as prev
from experiments.cale.causal_stats import check

ROOT = prev.ROOT
SEED = 282971
PANELS = prev.PANELS
PINS, MODES = prev.PINS, prev.MODES
PRIOR = "0f3eab4a19a8977b3f061d2b0ce396661a55f0c23965ae1bac7d4d0ec061c73d"
WEIGHT = prev.WEIGHT
PHRASES = tuple(itertools.product(("copy", "report"), ("Reply", "Answer")))
FRAMES = tuple((*item, cue) for item in PHRASES for cue in ("first", "last"))
EDITS = ("native", "swap", "plus", "minus", "both2", "both4")
FAMILY = 4096
PLAN = {
    "prior": PRIOR,
    "seed": SEED,
    "matrix": WEIGHT,
    "frames": FRAMES,
    "edits": EDITS,
    "family": FAMILY,
    "input": "Two panels of 96 new paired six-item lists. Same baseline and stability gates as 398 on all eight frames (both recipients >=80/96 strict and each block >=17/24 and mean lead positive). Require single distinct tokens for verb, reply and cue with exact 398 diagonal prompts. No dropping cells. Compare J responses separately in JB and JD. Both pin values for product 241 and both directions as 398.",
    "geometry": "At layer 38 final token split x (normalized input to injection) into four 2048 blocks. Record d=x.(w2-w4)/4 and t=x.rotate(w4-w2)/4 as sums of block contributions, evaluated in double, and actual BF16 logits divided by four and gains. Rotation as in 398 plus. For minus vs swap the predicted excess of the logit gap is 2(d-t). Test both signs of four simple token effects, interaction and diagonal on d,t,d-t,native gain gap, minus minus swap gain gap, and the corresponding lead and J-margin reader contrasts. Use same stems, last cue. Also report first. Attribute a consistent direction to a word only if both simple effects pass in both panels. Separately require signed changes that dominate either sign of both other simple effects for dominance. No semantic generalization.",
    "control": "Keep both orthogonal weight controls from 398. Also evaluate the exact four corners (a,b),(b,a),(a,a),(b,b) for native gains a=g2, b=g4 at fixed signals and other gains. Relative to ((a+b)/2,(a+b)/2) all have identical norm and the common and differential axes are perpendicular. Retain zero dose. Exchange and restoration checked at projection and gain stage. Do not claim a new parameter edit for common changes.",
    "transfer": "Direct head 5 replay at fixed other writes. For each gain setting use its own two baselines with final mixer recomputed and also compare both source displacements at common reader 4, native RMS and gate as in 398. Record full vocabulary lead, J-minus-partner, ties and wins. Define gap = effect from source 2 minus 4 at common reader, orient insertion and repair as in 398. Require positive native gap and negative swapped gap, superiority of native minus swap over both signs of both2 minus both4, both common gaps within +/-0.05, and larger last versus first J-margin contrast for both directions of common change. Test gains, both scores, both clamps and directions, all phrases and panels. Evaluate weight-space controls separately against swap. For intact mixer direct effect test swap minus native against both signs of both2 minus both4 and strict native/swap sign tests as in 398. No updating downstream writes.",
    "next": "Choose token for a new upstream intervention by larger minimum of the four paired mean simple effects on d-t, then verb before reply. For this token select the block with greatest minimum paired signed simple effect on d-t. Ties by lower index. Both choices exploratory, even if eligibility or dominance fails.",
    "tests": "Paired four 24-stem blocks, two 1.2M stratified bootstrap lower bounds all strictly positive at .025/4096, exact one-sided sign for strict wins. Family cap counts each one-sided test. Retain misses and distinguish the simple word effects, matched gain, fixed parameter and intact tests.",
}


def inventory():
    f = anchor.prev.prev.prev.f
    _, seen = f.d.history()
    for row in f.d.pairs() + f.pairs() + anchor.prev.prev.prev.pairs():
        seen.update(map(frozenset, row))
    full = set()
    sources = [
        anchor.prev,
        prev.prev.prev.prev.prev,
        prev.prev.prev.prev,
        prev.prev.prev,
        prev.prev,
        prev,
    ]
    for x, y in itertools.chain(
        itertools.chain.from_iterable(anchor.sets()), *(s.pairs() for s in sources)
    ):
        seen.add(frozenset(x[:-1]))
        full.update([frozenset(x), frozenset(y)])
    check((len(seen), len(full)) == (24448, 2880), "inventory")
    return seen, full


def fresh(seed, seen, full):
    rng = random.Random(seed)
    out = []
    for panel in PANELS:
        pool = [
            t
            for t in itertools.combinations(anchor.prev.prev.prev.f.p.task.ABC, 5)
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
    return out


@lru_cache(maxsize=1)
def pairs():
    return fresh(SEED, *inventory())


def layout(job, rows=None):
    check(job in (0, 1, 2), "worker")
    rows = pairs() if rows is None else rows
    return [
        ([s for pair in rows[96 * i + job : 96 * (i + 1) : 3] for s in pair], frame)
        for i in range(2)
        for frame in FRAMES
    ]


def encode(tok, words, frame):
    verb, reply, cue = frame
    # The two original templates must differ only in the two instruction tokens.
    left, right = [
        anchor.encode(tok, words, tag + "_" + cue) for tag in ("copy", "report")
    ]
    template = anchor.TASKS[0][0].replace("copy", verb).replace("Reply", reply)
    tasks = ((template, ("first", "last")),)
    rows = []
    for word, a, b in zip(words, left, right, strict=True):
        change = [i for i in range(64) if a[i] != b[i]]
        check(len(change) == 2 and change[0] < 23 < change[1] < 40, "two tokens")
        ids = a.copy()
        for i, use in zip(change, (verb == "report", reply == "Answer"), strict=True):
            if use:
                ids[i] = b[i]
        check(
            anchor.prev.prev.prev.p.task.encode(tok, word, tasks)[int(cue == "last")]
            == ids,
            "factorial",
        )
        rows.append(ids)
    return rows


def spec():
    return {
        "plan": lab_plan.digest(PLAN),
        "index": prev.spec()["index"],
        "prior": prev.spec(),
        "pairs": lab_plan.digest(pairs()),
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
