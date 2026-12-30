"""Preregister bounded restoration and channel-specific readout interventions."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_lime as old
from experiments.cale.causal_stats import check

ROOT, PRIOR, FRAMES = old.ROOT, old.PRIOR, old.FRAMES
PANELS, NULLS, MASKS = old.PANELS, old.NULLS, old.MASKS
ARMS, FULL, NATIVE = old.ARMS, old.FULL, old.NATIVE

SEED = 606193
FAMILY = 262144
METRICS = ("ca", "db", "fixed", "margin", "win")
CHANNELS = {"c129": (129, "curve", "ca"), "c116": (116, "cross", "db")}
QUARTERS = ("q25", "q50", "q75", "restore")
MOVES = (
    *QUARTERS,
    "sw_drop",
    "sw_clip",
    "sw_reverse",
    "nt_drop",
    "nt_clip",
    "nt_reverse",
)
FOCUS = ("restore", "sw_drop", "nt_drop")
ARCS = ("value", "scale", "live")
PARTS = (*ARCS, "rms", "gate")
MATRICES = ("original", "edit", *NULLS)


def arm(matrix, k, step):
    return k if matrix == "original" and step == "live" else f"{matrix}_{k}_{step}"


def start(k):
    return "host" if k.startswith("nt_") else "switch"


def links():
    tests = {f"inc_{b}": (b, a) for a, b in itertools.pairwise(QUARTERS)}
    for branch in ("sw", "nt"):
        for other in ("clip", "reverse"):
            tests[f"{branch}_vs_{other}"] = (branch + "_drop", branch + "_" + other)
    for matrix in ("original", "edit"):
        for k in FOCUS:
            for q, a, b in (("rms", "scale", "value"), ("gate", "live", "scale")):
                tests[arm(matrix, k, q)] = (arm(matrix, k, a), arm(matrix, k, b))
    return tests


DERIVED = links()
DIRECT = {k: start(k) for k in MOVES}
for matrix in ("original", "edit"):
    for k in FOCUS:
        for stage in ARCS:
            DIRECT[arm(matrix, k, stage)] = arm(matrix, start(k), "live")
LOSSES = {f"loss_{k}_{s}": (k, s) for k in FOCUS for s in PARTS}
TESTS = (*DIRECT, *DERIVED, *LOSSES)
PLAN = {
    "index": 505,
    "seed": SEED,
    "family": FAMILY,
    "panels": PANELS,
    "frames": FRAMES,
    "metrics": METRICS,
    "channels": CHANNELS,
    "direct": DIRECT,
    "derived": DERIVED,
    "losses": LOSSES,
    "505": "Freeze shared expert 129 SiLU curvature and 116 cross product from 501. Probe both on each of two new AC and two new BD panels, 96 unique stems per panel with exclusions through 504 as in 501. Disclose historical unordered suffix overlap. No screening. Same live attention and stream 1 fixed. Verify all eight subsets of 0,2,3 and both nonlinear decompositions. Predict bounded switch-to-host restoration follows the correct ending while unbounded term deletions favor C or D even on A or B. Alternatives include cue-independent bias, prior wording specificity and source overshoot.",
    "506": "Interpolate 25,50,75,100 percent of the switched-to-original scalar difference. At each endpoint remove the prescribed term as in 501, clamp to the measured interval or reflect the realized deletion around that endpoint. Apply paired controls in both directions. Report overshoot and out-of-range scores as descriptive. Test adjacent increments, raw minus clipped and raw minus reflected. Require reflected RMS length ratio within 5 percent for each worker and ending and disallow zero group dose. Input rounding in BF16. Preserve host background except the selected product. Require undo through full-vocabulary logits.",
    "507": "Edit only the selected shared down-projection column. Remove its projection along the unit A-minus-C (129) or B-minus-D (116) LM-head difference. Compare with two equal-length orthogonal changes to the same column, zero the whole column as a blocking control and restore the original weights and all tested endpoints. Require <=5 percent remaining projection, length error and absolute cosine for weight controls. Measure original-minus-edited response against original-minus-rotated responses with each branch using its own source and ending. Predict loss of the corresponding pair response. No inference of necessity from an edited null.",
    "508": "For restoration and both raw deletions, replay the actual final mixer holding source RMS and gate, then recomputing RMS, then gate. Test all three effects, two adjacent differences, and sensitivity of all five to the weight edit. For ordinary and cut effects compare against both rotations of the corresponding displacement before the final mixer, with identical frozen controls and source. For differences subtract the paired rotations before magnitudes. Use 501 eligibility and grouped rotation geometry at every contributing site. For weight losses test against both absolute changes under weight rotations. Signed C-A and D-B regardless of ending plus target minus frozen rival, moving margin, strict wins. One-sided exact sign tests on 96 stem-level votes against zero and both absolute controls, both signs. Require positive balance in all four blocks of 24, p<.025/262144, all four wordings and both independent panels. 32 frames x 2 endings x 2 columns x 59 contrasts x 5 metrics x 6 tails = 226560 tests. Bootstrap 10000 draws with wordings clustered by list. Distinguish robust answer margins (both definitions) and specific pair shifts. No selection based on test answers.",
}


def columns(i):
    return [v[0] for v in CHANNELS.values()]


def history():
    five, six, middle = old.history()
    for a, b in old.pairs():
        check(
            frozenset(a[:5]) not in five and frozenset(a[1:5]) not in middle,
            "501 overlap",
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
    ref = old.spec()
    check(
        ref == json.loads((ROOT / "pivot-lime-inputs.json").read_bytes()),
        "501 reference",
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
