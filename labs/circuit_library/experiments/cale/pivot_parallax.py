"""Freeze a within-list position crossover and clean-anchored reader contrasts."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_beacon as prior
from experiments.cale import pivot_ribbon as ref
from experiments.cale.causal_stats import check

ROOT, PRIOR, FRAMES = ref.ROOT, ref.PRIOR, ref.FRAMES
PANELS = ("last", "first", "cross")
SEED = 286327
FAMILY = 8192
NATIVE, FULL = ref.NATIVE, ref.FULL
SOURCES = ("core", "core.plus", "core.minus")
STATES = ("clean", "clamped")
READERS = (
    "original",
    "erase",
    "erase_plus",
    "erase_minus",
    "invert",
    "invert_plus",
    "invert_minus",
    "restore",
)
CONTROLS = ("15", "core", "back", "instruction", "signal", "return")
ARMS = (
    NATIVE,
    FULL,
    "core",
    "rest",
    "instruction",
    "signal",
    "remainder",
    *(k + "." + t for k in CONTROLS for t in ("plus", "minus")),
)
PLAN = {
    "version": 421,
    "seed": SEED,
    "head": prior.HEAD,
    "calibration": ref.CALIBRATION,
    "panels": PANELS,
    "frames": FRAMES,
    "arms": ARMS,
    "controls": CONTROLS,
    "reader": READERS,
    "states": STATES,
    "family": FAMILY,
    "sample": "Ninety-six disjoint middle sets, same spare and middle across three panels. y....[B,D], [B,D]....y, [B,D]....[D,B]. Randomize order once per middle. In the third panel changing only the cue selects the other answer. Both cues, both letters, all four wordings. Never pool rewrites as new subjects. First two sets exchange one token, third swaps two.",
    "421": "Test 418's BD direction restricted to streams 0+2 at layer 38 position 63 without fitting. Transfer from the peer and restore the projected component in the entire peer state. Separately exchange same-list first versus last cue at this site including its projection and complement. Match both signs of orthogonal rotations at recipient and for rescue at donor. Record the scalar on the frozen axis. Hold three writes fixed for the peer projection and both rotations as in 419.",
    "421 test": "T means originally strictly correct then sole opposite B/D wins. Include all trials. Test full and component T above zero and both forward rotations, loss of actual wins. Require fewer T and recovered wins in the complement vs full and lower T than both backward rotations. For peer additionally require T above unasked cue and 95% of original unasked correct retained on one-token panels. Require controlled T and correct loss for the clamped core too. On cross, test same-list cue swaps separately at each cue, require both endpoints. X signed core coefficients oriented by the 414 B-D vector must favor B over D under each cue separately and the within-word first-minus-last changes must reverse between the two orders. Compare peer and instruction T with both signs. No equivalence claim from failure.",
    "422": "Same sample. For the native and clamped core mixer outputs project with the original vocabulary rows then erase or reflect 420's frozen B/D component. Both signed weight rotations at each dose. Score against the exact best of the untouched vocabulary. Restore from a separate save. Compare raw edits to per-example logit interventions using the clean two-logit offset alone (bias) or subtracting it from the edited outputs (anchor). The latter preserves both clean scores exactly. No answer labels in either adjustment. These are diagnostics, not new fixed weights.",
    "422 test": "For each target cell and each dose test oriented clean margin loss and attenuation of clean minus clamped score above one logit and over both rotations. Test loss of clean correct, suppression of T and original recovery vs unchanged and both rotations. For bias and anchor test suppression and recovery also vs raw. Anchor requires controlled 421 direct effect, score attenuation, suppression and recovery over both controls. Asymmetry for erasure: within stem, B minus D for actual clean retention (strict correct both before and after), correct recovery conditional only through indicator products (joint 421 recomputed and clamped T and post-edit original win), and joint recovery plus preserved clean correctness, each sign, each method. Confirm B preference only for positive raw contrasts in all four wordings; require a paired reduction after anchoring to link asymmetry to the clean shift. Measure ties and third-token outcomes. Analyze raw effects on unasked cue separately.",
    "gates": "Per panel require native correct >=80/96 per endpoint, >=17 and mean lead positive per block of 24 at both cues for that wording. Actual rotation length error and absolute cosine <=.05 for each batch and aligned direction on both cues. 420 geometry unchanged. Exact one-sided paired sign tests (discard ties), p<.025/8192 and all four 24-stem blocks strictly positive. Include failures, no aggregation across endpoints to pass a test. One family for both analyses, count and check. Confirm each hypothesis only across all applicable wordings and both answers unless directional asymmetry. Last-only panel replicates prior contrast on fresh lists. First and crossed questions are new scope.",
}


def history():
    a = ref.arrow
    b = ref.prev.prev.prev.prev.prev.prev
    seen, full = a.ruler.history()
    for module in (
        a.ruler,
        a.hinge,
        a.chord,
        a.prev,
        a,
        b.prev.prev,
        b.prev,
        b,
        ref.prev.prev.prev.prev.prev,
        ref.prev.prev.prev.prev,
        ref.prev.prev.prev,
        ref.prev.prev,
        ref.prev,
        ref,
    ):
        for x, y in module.pairs():
            seen.add(frozenset(x[:-1]))
            full.update(map(frozenset, (x, y)))
    check((len(seen), len(full)) == (28960, 11904), "exclusions through 420")
    return seen, full


@lru_cache(maxsize=1)
def pairs():
    rng = random.Random(SEED)
    alphabet = "ACEFGHIJKLMNOPQRSTUVWXYZ"
    seen, full = history()
    pool = list(itertools.combinations(alphabet, 4))
    rng.shuffle(pool)
    groups = [[], [], []]
    for mid in pool:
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
    prev = prior.spec()
    return {
        "plan": lab_plan.digest(PLAN),
        "prior": prev,
        "index": prev["index"],
        "pairs": lab_plan.digest(pairs()),
    }


def encode(tok, job, rows):
    g = ref.arrow.ruler
    out = [g.phrase.encode(tok, words, frame) for words, frame in g.layout(rows, job)]

    def differences(a, b):
        return [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]

    for i, batch in enumerate(out):
        for flip, idx in ((4, 21), (2, 27), (1, 23)):
            check(
                all(
                    differences(x, y) == [idx]
                    for x, y in zip(batch, out[i ^ flip], strict=True)
                ),
                "factor",
            )
        check(
            all(
                differences(x, y) == ([55], [40], [40, 55])[i // 8]
                for x, y in zip(batch[::2], batch[1::2], strict=True)
            ),
            "positions",
        )
    return out


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
