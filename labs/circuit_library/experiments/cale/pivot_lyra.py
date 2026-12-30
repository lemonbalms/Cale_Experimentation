"""Held-out test of frozen output rows and position-matched residual displacements."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_agate as source
from experiments.cale.causal_stats import check

ref = source.prev
ROOT, PRIOR, FRAMES, PANELS = ref.ROOT, ref.PRIOR, ref.FRAMES, ref.PANELS
NATIVE, FULL = ref.NATIVE, ref.FULL
SEED, FAMILY = 286819, 16384
CONTROLS = ("15", "core", "back", "match")
ARMS = (
    NATIVE,
    FULL,
    "core",
    "rest",
    "match",
    *(k + "." + side for k in CONTROLS for side in ("plus", "minus")),
)
SOURCES = tuple(k + post for k in ("core", "match") for post in ("", ".plus", ".minus"))
HELD = (NATIVE, *(k + ".7" for k in SOURCES))
STATES = ("clean", "held", "live")
AXES = ("original_axis", "protected", "held", "live")
TREATMENTS = tuple(f"{k}.{d}" for k in AXES for d in (1, 2))
SUFFIXES = ("", "_plus", "_minus")
READERS = ("original", *(k + s for k in TREATMENTS for s in SUFFIXES), "restore")
PLAN = {
    "version": 424,
    "seed": SEED,
    "frames": FRAMES,
    "panels": PANELS,
    "arms": ARMS,
    "held": HELD,
    "states": STATES,
    "reader": READERS,
    "family": FAMILY,
    "design": "96 new middle sets disjoint from 421, both five-letter subsets and all six-letter sets excluded through 421, same three paired layouts and eight prompts as 421. No selection after evaluation. Reuse 414 normalized 0+2 axis at 38/63. Restore via complement and undo. Full vocabulary first token, strict wins, paired original-to-opposite transfers T, keep all observations. Require both cue baselines at least 80/96 and each block at least 17/24 with positive mean lead for each letter.",
    "424": "Test full, core, core with three writes clamped as 421 including rotations, unasked retention, reversed restoration and over-unasked T. Compare L asking last with F asking first, X last with X first on the very same middle and target letter. Reapply the signed movement on the recipient axis with the absolute projected length of the paired other position. If sign is zero keep zero and fail length gate. This swaps magnitudes with no centering. For unasked L/F use the analogous other unasked magnitude. Also evaluate both signed perpendicular controls about the recipient and hold the three later writes fixed as for core. Matched interventions are separate from natural exchanges and have no full-swap complement test. For all arms require group rotation length and cosine errors <=.05 at input as in 421. Also require matched and source realized lengths within .05 by batch and endpoint. Report individual misses.",
    "length": "For each layout pair, wording, answer and live or clamped path test both signs of last T minus first T under natural movements and at each common magnitude. Test both signs of the within-first and within-last change with magnitude, and last versus first absolute coefficient difference. Position difference survives equalization only if positive last>first at both common lengths, both baselines eligible and geometry passes, and larger-transfer arm passes its own controlled test. Magnitude contributes when both within-position shifts are positive for the last-derived magnitude with successful controls on higher-transfer arm. Failed contrasts do not prove equality.",
    "425": "One fixed global row edit for all held-out prompts. Subtract radius times each frozen unit direction from B, add to D. Both signed control directions per axis as in 423. Two fixed radii, 0.28009662579727285 and twice that, same number of rows. No rescaling or anchor using held-out states. Require all corresponding BF16 realized lengths within .05 of target and absolute treatment-control cosine <=.05. Require clean-mean residual leakage below .05 logits after rounding for the three protected edits and their controls. Report any failures. Verify restoration from separate saved rows, byte-identical archival scores, and invariant other logits.",
    "criterion": "On native, live core and clamped core compare each edit with unchanged rows and both matched rotations. Per path test T suppression, recovery of actual correct and attenuation of oriented clean-minus-edited-state B-D response (above one logit and above both controls). Separately test clean damage and mean absolute gap change descriptively. Require gated 424 transfer on that path, eligible geometry, all three controlled effects, and >=95% retention of previously correct clean choices. Also record whether >=90% of all clean B-D gaps stay within one logit of baseline. Strong reproduction additionally requires this gap gate and recovery of >=95% of original transfers. Report unasked clean losses. Compare to unprotected edit at same radius on clean retention and protected recovery (originally transferred, both clean and after now correct) by both signs. All eight wording-by-letter cells per panel/cue required. Paths separate. No tuning.",
    "statistics": "Use 421 exact one-sided paired sign tests at .025/16384 and require net positive count in each of four 24-group blocks. No pooling across wordings or endpoints for decisions. Count tests over the two studies and controls, ensure within family. The calibration average bound refers only to calibration in real arithmetic.",
}


def partner(i):
    return i ^ (1 if i >= 16 else 9)


def history():
    seen, full = ref.history()
    old = set()
    for row in ref.pairs():
        for w in row:
            seen.update((frozenset(w[1:]), frozenset(w[:-1])))
            full.add(frozenset(w))
            old.add(frozenset(w[1:5]))
    check((len(seen), len(full), len(old)) == (29248, 12192, 96), "421 inventory")
    return seen, full, old


@lru_cache(maxsize=1)
def pairs():
    rng = random.Random(SEED)
    alphabet = "ACEFGHIJKLMNOPQRSTUVWXYZ"
    seen, full, old = history()
    pool = list(itertools.combinations(alphabet, 4))
    rng.shuffle(pool)
    groups = [[], [], []]
    for mid in pool:
        if frozenset(mid) in old:
            continue
        m = "".join(rng.sample(mid, 4))
        for spare in rng.sample(alphabet, len(alphabet)):
            if spare in mid:
                continue
            tails = [frozenset(m + c) for c in "BD" + spare]
            sets = [frozenset(m + c) for c in ("BD", "B" + spare, "D" + spare)]
            if not seen.isdisjoint(tails) or not full.isdisjoint(sets):
                continue
            seen.update(tails)
            full.update(sets)
            order = rng.sample("BD", 2)
            groups[0].append([spare + m + c for c in order])
            groups[1].append([c + m + spare for c in order])
            groups[2].append(
                [c + m + d for c, d in zip(order, order[::-1], strict=True)]
            )
            break
        if len(groups[0]) == 96:
            break
    check(all(len(g) == 96 for g in groups), "paired sample")
    return list(itertools.chain.from_iterable(groups))


@lru_cache(maxsize=1)
def spec():
    prev = source.spec()
    return {
        "plan": lab_plan.digest(PLAN),
        "prior": prev,
        "index": prev["index"],
        "pairs": lab_plan.digest(pairs()),
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
