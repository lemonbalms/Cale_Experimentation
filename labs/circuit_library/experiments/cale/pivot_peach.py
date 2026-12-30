"""Preregister mixer mediation and cue interchange on independent stems."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_mango as old
from experiments.cale.causal_stats import check

ROOT, PRIOR, FRAMES = old.ROOT, old.PRIOR, old.FRAMES
PANELS, NULLS, MASKS = old.PANELS, old.NULLS, (0, 13)
ARMS, FULL, NATIVE = old.ARMS, old.FULL, old.NATIVE

SEED = 1892517
FAMILY = 262144
CHANNELS = old.CHANNELS
MATRICES = ("original", "raw")
SOURCES = ("own", "cross", "opposite", "foreign")
# At the restored value cross three binary inputs. 1=direct RMS, 2=value
# feeding the gate, 4=RMS feeding the gate. Position 8 is the switched origin.
EFFECTS = {
    "frozen": {0: 1, 8: -1},
    "live": {7: 1, 8: -1},
    "update": {7: 1, 0: -1},
    "rms": {1: 1, 0: -1},
    "gate": {6: 1, 0: -1},
    "joint": {7: 1, 6: -1, 1: -1, 0: 1},
    "rms_last": {7: 1, 6: -1},
    "gate_last": {7: 1, 1: -1},
    "gate_value": {2: 1, 0: -1},
    "gate_rms": {4: 1, 0: -1},
    "gate_joint": {6: 1, 4: -1, 2: -1, 0: 1},
    "rms_both": {7: 1, 2: -1},
    "gate_minus_rms": {6: 1, 1: -1},
}
READS = ("own", "cross", "opposite", "own_minus_opposite")
# Order of the four cells: last on last, first on last, last on first, first on first.
# First index is the source of the scalar pair. Second index is the recipient.
CUES = {
    "natural": (1, 0, 0, -1),
    "context_last": (1, 0, -1, 0),
    "context_first": (0, 1, 0, -1),
    "scalar_last": (1, -1, 0, 0),
    "scalar_first": (0, 0, 1, -1),
    "interaction": (1, -1, -1, 1),
}
PLAN = {
    "index": 517,
    "seed": SEED,
    "family": FAMILY,
    "panels": PANELS,
    "frames": FRAMES,
    "masks": MASKS,
    "channels": CHANNELS,
    "matrices": MATRICES,
    "sources": SOURCES,
    "effects": EFFECTS,
    "reads": READS,
    "cues": CUES,
    "517": "Independent four 96-stem panels, same historical exclusions through 516, no screening. Restore shared 129 or 116 alone on each prompt as in 513 after incoming switch 0,2,3 under host attention. Compare unmodified and raw component removed. Require complete block at zero column, column geometry, weights and original logits after undo. Primary event is C-A at 129 under raw cut and last cue ending C. Predict opposing live update after positive frozen restoration. Check A and both B,D at 116 as controls.",
    "518": "Read two FP64 vocabulary rows from the native BF16 mixer for each state. Replay all eight combinations with restored value held fixed. Toggle direct inverse RMS, value feeding the gate, and inverse RMS feeding the gate independently. Compare actual update to direct inverse RMS only, final gate only and their joint difference. For the gate separate effects of changing value, normalization and their combination. Require endpoint equality and numerical closure, compare the linear prediction to live and frozen, report errors descriptively. Compare both application orders and gate minus direct RMS. Do not infer dominance from an absent effect.",
    "519": "On each recipient interchange both actual scalar endpoints with the other cue of the very same list or with the opposite ending, keeping all other products, writes, gates upstream and host residual fixed. Compare last vs first recipient at fixed last and fixed first input, and last vs first scalar pair in both recipients. Test interaction and natural difference. Additional descriptive donor is next list in worker at same ending and wording, linked rows are not independent. Require exact use of the donor values and recipient full undo. Evidence of cue dependence requires the direct matched contrast above controls, not a difference in significance.",
    "520": "Rotate each recipient displacement before the mixer both ways as in 509. Recompute all eight states on both rotations. For differences subtract paired rotations before magnitude. Each comparison must pass both signs tested separately against zero and each absolute control with the 509 eligibility and geometry. Require positive net signs in four 24-stem blocks, exact one-sided p<.025/262144 in all four wordings and two independent panels for one common sign. 32 frames x 2 endings x 2 channels x 2 matrices x 4 reads x 13 effects x 6 tails plus 16 paired frames x 2 endings x 2 channels x 2 matrices x 6 cue contrasts x 13 effects x 6 tails = 139776. Bootstrap 10000 draws resampling stems with wordings together. Do not equate a pair-score effect with an accuracy change.",
}


def columns(i):
    return [v[0] for v in CHANNELS.values()]


def history():
    five, six, middle = old.history()
    for a, b in old.pairs():
        check(
            frozenset(a[:5]) not in five and frozenset(a[1:5]) not in middle,
            "513 overlap",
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
        ref == json.loads((ROOT / "pivot-mango-inputs.json").read_bytes()),
        "513 reference",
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
