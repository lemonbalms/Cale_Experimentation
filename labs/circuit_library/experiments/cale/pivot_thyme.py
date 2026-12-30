"""Preregister causal tests of paired wording effects on 384 held-out stems."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_sorrel as old
from experiments.cale import pivot_thyme_screen as screen
from experiments.cale.causal_stats import check

ROOT, PRIOR, FRAMES = old.ROOT, old.PRIOR, old.FRAMES
PANELS, WORDS, VARIANTS = old.PANELS, old.WORDS, old.VARIANTS
SEED = 723545
STEPS = screen.STEPS
SITES = {"a": "38a", "m": "38m"}
SCREEN = "8c2c4dddf1b29d831d3d227494c7c973d56d8162f3c9c420e6bc2d3948038e78"
# Both cues, all four panels. Cross all wording pairs at the terminal projection.
# Intervene upstream on the maximally separated pair only, both directions.
TRACED = (0, 3)
EARLY = ("31a", "34m", "36a")
LATE = ("38a", "38m")
PATHS = {
    "a": ("38a",),
    "m": ("38m",),
    "am": LATE,
    **{k: (k,) for k in EARLY},
    "early": EARLY,
    "cut": EARLY,
    "all": EARLY + LATE,
}
CONTRASTS = {"via": ("early", "cut"), "extra": ("all", "am")}
ROUTES = ("live", "P", "T", "PT", "joint")
SIGNALS = ("P", "T")
METRICS = ("strict", "margin", "peer", "gap", "target", "partner", "rival", "other")
ENDPOINTS = ("host", "PT", "write", "joint")
FAMILY = 262144
# Per ending: five readouts by three paths, two signal measures per path,
# plus the 39 MLP contrast at shifted and unshifted origins at every wording.
TAILS = (
    (
        16 * (len(PATHS) + len(CONTRASTS)) * (len(ROUTES) * len(METRICS) + len(SIGNALS))
        + 32 * 2 * len(METRICS)
    )
    * 2
    * 6
)
PLAN = {
    "index": 545,
    "seed": SEED,
    "screen": SCREEN,
    "sites": SITES,
    "words": WORDS,
    "frames": FRAMES,
    "panels": PANELS,
    "variants": VARIANTS,
    "paths": PATHS,
    "contrasts": CONTRASTS,
    "routes": ROUTES,
    "metrics": METRICS,
    "signals": SIGNALS,
    "traced": TRACED,
    "tails": TAILS,
    "family": FAMILY,
    "545": "Confirm contributions on 384 new pairs disjoint from 541 and earlier sets of first five, middle four and complete six. Report final-five overlap. Record paired signal differences across all 78 sites at all four wordings vs each other. Use the frozen 414 axes. Separate calibrated signed projection P and full T. Compare with the preregistered two AC1 541 discovery sites. Shares are energy-normalized accounting, not causality. Keep primary sites fixed. In the historical data the P and T peaks diverge. Add a secondary test at the two largest minimum-worker P attention shares (31a and 36a) and largest P post-attention share (34m), individually, together, and in combination with 38. No further selection.",
    "546": "Hold all other token inputs and prefix fixed. Exchange last-position net additions from the other extreme wording for each end of each pair, at attention (a), post-attention (m), and both together (am). At the second site recompute downstream input before replacing the write. Rerun remaining layers including fresh routes. Restore original increments on a separate branch and require exact native state and full vocabulary. Measure per-stem changes dotted with the intended paired P and T shift. Predict joint positive transfer in both and assess separate sites. Test whether the early triplet moves P and the late pair moves T preferentially. In cut, clamp both net writes of 38 to native for the early triplet and its controls. Compare early minus cut paired changes as a mediation test, full vs late alone as a conditional test. Signed controls rotate each realized replacement from its own local origin within streams. Fixed no-intervention and matched geometry.",
    "547": "Read shifted signal at input 39. Test live native output, transplant P alone or T alone on top of the other native paired displacement, both (PT), and shifted attention-locked joint with fresh MLP. For all transplants use original host. Predict a positive ending-minus-partner change for copy Reply to report Answer, reversal on return in the last cue. Require matching two independent panels in both directions. Separate first cue and BD. Log strict token winners separately. Never condition on winners.",
    "548": "Compare 39 MLP write change at fixed native and PT origins, attention locked. Separate partner logit, original target, margin vs best outside-pair competitor, and frozen best outside-pair score. Compare rotations of the final realized shift from each origin. Predict partner rise with PT for C to A. No claim of selectivity if the first control replicates the same sign. All confirmatory contrasts test both signs against zero and absolute effects of two rotations with one-sided exact paired p<.025/262144, positive votes in each consecutive block of 24, baseline criteria of study 541. Match doses within 5 percent and absolute cosine <=.05 for every worker and ending, total and all moving streams, nonzero total. Control joint effects at both sites. Keep stems together for 10000 bootstrap draws. All other contrasts descriptive.",
}


def history():
    five, six, middle = old.history()
    for a, b in old.pairs():
        check(
            frozenset(a[:5]) not in five and frozenset(a[1:5]) not in middle,
            "541 overlap",
        )
        five.update(frozenset(x) for x in (a[:5], a[1:], b[1:]))
        six.update(map(frozenset, (a, b)))
        middle.add(frozenset(a[1:5]))
    return five, six, middle


@lru_cache(maxsize=1)
def pairs():
    five, six, middle = history()
    pool = list(itertools.combinations("EFGHIJKLMNOPQRSTUVWXYZ", 4))
    rng = random.Random(SEED)
    rng.shuffle(pool)
    rows = []
    for k in range(384):
        label = PANELS[k % 4][:2]
        while pool:
            seq = pool.pop()
            m = frozenset(seq)
            if m in middle:
                continue
            letters = "EFGHIJKLMNOPQRSTUVWXYZ"
            for first in rng.sample(letters, len(letters)):
                prefix = m | {first}
                full = {prefix | {c} for c in label}
                if first in m or prefix in five or not full.isdisjoint(six):
                    continue
                stem = first + "".join(rng.sample(seq, 4))
                rows.append([stem + c for c in rng.sample(label, 2)])
                five.add(prefix)
                six.update(full)
                break
            else:
                continue
            break
        check(len(rows) == k + 1, "unused lists")
    return [pair for j in range(4) for pair in rows[j::4]]


@lru_cache(maxsize=1)
def spec():
    calibration = json.loads((ROOT / "pivot-thyme-screen.json").read_bytes())
    check(
        calibration == screen.select(calibration["workers"])
        and calibration["sites"] == SITES
        and lab_plan.digest(calibration) == SCREEN,
        "historical calibration",
    )
    ref = old.spec()
    check(
        ref == json.loads((ROOT / "pivot-sorrel-inputs.json").read_bytes()),
        "541 reference",
    )
    return {
        "index": ref["index"],
        "block": 0,
        "previous": lab_plan.digest(ref),
        "plan": lab_plan.digest(PLAN),
        "pairs": lab_plan.digest(pairs()),
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
