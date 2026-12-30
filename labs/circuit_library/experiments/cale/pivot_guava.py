"""Preregister four inverse RMS interventions and forecasts on independent stems."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_peach as old
from experiments.cale.causal_stats import check

ROOT, PRIOR, FRAMES = old.ROOT, old.PRIOR, old.FRAMES
PANELS, NULLS, MASKS = old.PANELS, old.NULLS, (0, 13)
ARMS, FULL, NATIVE = old.ARMS, old.FULL, old.NATIVE

SEED = 1759521
FAMILY = 262144
CHANNELS = old.CHANNELS
MATRICES = ("original", "raw")
SOURCES = ("own", "cross")
CUES = old.CUES
# Native mixer outputs are read on two FP64 vocabulary rows. At the
# restored value the gate stays at its source except for the live endpoint.
STATES = (0, 1, 2, 4, 8, 14, 13, 11, 7, 15, "dot", "energy", "live", "source")
EFFECTS = {
    "frozen": {0: 1, 13: -1},
    "live": {12: 1, 13: -1},
    "update": {12: 1, 0: -1},
    "direct": {9: 1, 0: -1},
    "dot": {10: 1, 0: -1},
    "energy": {11: 1, 0: -1},
    "drop_dot": {9: 1, 11: -1},
    "drop_energy": {9: 1, 10: -1},
    "dot_vs_energy": {10: 1, 11: -1},
    **{f"solo{j}": {1 + j: 1, 0: -1} for j in range(4)},
    **{f"omit{j}": {9: 1, 5 + j: -1} for j in range(4)},
    **{f"rest{j}": {5 + j: 1, 0: -1} for j in range(4)},
    **{
        f"solo{j}_vs_{k}": {1 + j: 1, 1 + k: -1}
        for j, k in itertools.combinations(range(4), 2)
    },
}
METHODS = ("geometry", "rounded", "cache")
TARGETS = ("frozen", "direct", "live")
ERROR_PAIRS = (("geometry", "rounded"), ("geometry", "cache"), ("rounded", "cache"))
PLAN = {
    "index": 521,
    "seed": SEED,
    "family": FAMILY,
    "panels": PANELS,
    "frames": FRAMES,
    "masks": MASKS,
    "channels": CHANNELS,
    "matrices": MATRICES,
    "sources": SOURCES,
    "states": STATES,
    "effects": EFFECTS,
    "cues": CUES,
    "methods": METHODS,
    "targets": TARGETS,
    "error_pairs": ERROR_PAIRS,
    "521": "Fresh panels under the 517 exclusions. Restore channel 129 or 116 alone from a 0,2,3 residual switch with attention held fixed. Test original and raw component removal, both scalar endpoints from the same or the other cue, and both directions. Require recipient and column undo, full endpoint and column block checks.",
    "522": "At restored value with gate held at source, update only one direct inverse RMS, all except it, none or all. Separate 2 times input dot displacement from displacement energy in the norm denominator. Require both solo and omission in the same direction for attribution to a branch, both alone and drop contrasts for a denominator term. Include direct pairwise contrasts. Predict negative direct response for C at 129 in the last minus first recipient contrast at last donor and for D at 116 in the interaction. Check A,B and both matrix conditions separately. Never infer dominance from absence of a control response.",
    "523": "Before restoring the scalar, forecast inverse RMS from source plus column times scalar step, sigmoid and gains. Predict frozen, direct and live two-row gap changes with continuous geometry, a rounded source projection or an FP64 source projection cache plus one column step followed by native operations. Neither cache has access to the restored projection. Compare across recipient and scalar changes. Relative L2 error <= .20 and sign agreement >= .85 in each panel, also report inverse RMS changes by stream. Distinguish numerical replay with extra source state from prediction by the ideal column alone.",
    "524": "Repeat mediator grid on both rotated displacements, subtract matched effects before absolute values, require 509 eligibility and geometry, all four 24-stem blocks and exact paired signs p < .025/262144 in all four wordings and both panels for one sign. Compare absolute forecast errors directly in both directions with identical eligibility and blocks against zero. 16 paired frames x 2 letters x 2 channels x 2 matrices x 10 comparisons x (27 effects x 6 tails + 3 method pairs x 3 targets x 2 tails) = 230400. Bootstrap 10000 draws with all wordings of a stem together. No claim of behavioral necessity from a score difference.",
}


def columns(i):
    return [v[0] for v in CHANNELS.values()]


def history():
    five, six, middle = old.history()
    for a, b in old.pairs():
        check(
            frozenset(a[:5]) not in five and frozenset(a[1:5]) not in middle,
            "517 overlap",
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
        ref == json.loads((ROOT / "pivot-peach-inputs.json").read_bytes()),
        "517 reference",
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
