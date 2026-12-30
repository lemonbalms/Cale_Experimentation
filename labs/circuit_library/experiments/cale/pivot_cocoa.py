"""Preregister within-stream norm terms and a precision ladder on independent stems."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_guava as old
from experiments.cale.causal_stats import check

ROOT, PRIOR, FRAMES = old.ROOT, old.PRIOR, old.FRAMES
PANELS, NULLS, MASKS = old.PANELS, old.NULLS, (0, 13)
ARMS, FULL, NATIVE = old.ARMS, old.FULL, old.NATIVE

SEED = 1405525
FAMILY = 524288
CHANNELS = old.CHANNELS
MATRICES = ("original", "raw")
SOURCES = ("own", "cross")
CUES = old.CUES
# Bit sets select the dot and energy terms independently in each stream.
GROUPS = {"0": 1, "3": 8, "03": 9}
GRID = {"fixed": (0, 0), "all": (15, 15)}
for label, mask in GROUPS.items():
    other = 15 ^ mask
    GRID.update(
        {
            f"solo{label}": (mask, mask),
            f"rest{label}": (other, other),
            f"dot{label}": (mask, 0),
            f"no_dot{label}": (other, 15),
            f"energy{label}": (0, mask),
            f"no_energy{label}": (15, other),
        }
    )
STATES = (*GRID, "live_no_dot3", "live_no_dot03", "live", "source")


def difference(left, right):
    return {STATES.index(left): 1, STATES.index(right): -1}


EFFECTS = {
    "frozen": difference("fixed", "source"),
    "live": difference("live", "source"),
    "direct": difference("all", "fixed"),
    "update": difference("live", "fixed"),
}
for label in GROUPS:
    EFFECTS.update(
        {
            "solo" + label: difference("solo" + label, "fixed"),
            "omit" + label: difference("all", "rest" + label),
            "dot" + label: difference("dot" + label, "fixed"),
            "drop_dot" + label: difference("all", "no_dot" + label),
            "energy" + label: difference("energy" + label, "fixed"),
            "drop_energy" + label: difference("all", "no_energy" + label),
            "dot_vs_energy" + label: difference("dot" + label, "energy" + label),
            "remaining" + label: difference("no_dot" + label, "fixed"),
        }
    )
EFFECTS.update(
    {
        "pair_vs_0": difference("solo03", "solo0"),
        "pair_vs_3": difference("solo03", "solo3"),
        "pair_vs_12": difference("solo03", "rest03"),
        "dot_pair_vs_0": difference("dot03", "dot0"),
        "dot_pair_vs_3": difference("dot03", "dot3"),
        "dot3_vs_0": difference("dot3", "dot0"),
        "joint": {
            STATES.index(k): v
            for k, v in (("solo03", 1), ("solo0", -1), ("solo3", -1), ("fixed", 1))
        },
        "live_drop_dot3": difference("live", "live_no_dot3"),
        "live_drop_dot03": difference("live", "live_no_dot03"),
    }
)
METHODS = ("bf16", "r2", "r4", "r8", "fp32", "fp64")
TARGETS = old.TARGETS
ERROR_PAIRS = tuple(itertools.combinations(METHODS, 2))
BEHAVIOR = (
    "source",
    "fixed",
    "dot3",
    "no_dot3",
    "solo03",
    "rest03",
    "all",
    "live_no_dot3",
    "live_no_dot03",
    "live",
)
TAILS = 16 * 2 * 2 * 2 * 10 * (37 * 6 + 15 * 3 * 2)
PLAN = {
    "index": 525,
    "seed": SEED,
    "family": FAMILY,
    "panels": PANELS,
    "frames": FRAMES,
    "masks": MASKS,
    "channels": CHANNELS,
    "matrices": MATRICES,
    "sources": SOURCES,
    "states": STATES,
    "grid": GRID,
    "effects": EFFECTS,
    "cues": CUES,
    "methods": METHODS,
    "targets": TARGETS,
    "error_pairs": ERROR_PAIRS,
    "native": BEHAVIOR,
    "525": "New 96-pair panels and exclusions through 524 as at 521. Same 0,2,3 switch with host attention. Cross cues at channel 129 or 116 in original and raw matrices. For C at 129 test the negative context effect with last donor. Require dot3 alone and removal from all to agree. Test energy and signed dot minus energy directly, also branch 0. Recompute the live gate with dot3 or dot03 held out separately. Verify column block, intermediate exchanges and full recipient undo. Report own-cue native accuracy and score gaps descriptively.",
    "526": "D at 116, cue interaction. Test streams 0+3 as a group against both single streams, remaining 1+2 and rotations. Require both introduction and omission for each branch, group and term. Joint minus singles measures nonadditivity separately. Do not equate a group effect with synergy. Retain A and B as controls. Require the 521 rotation gate in aggregate and for all four individual streams, per ending and worker.",
    "527": "Cache the switched projection before restoration. Compare an FP32 source rounded to BF16 alone or plus 2,4,8 packed residual bits per coordinate, FP32 without TF32 and FP64. Residual bins use BF16 local spacing and midpoint reconstruction. Add column times step in FP64 then replay downstream in model precision. No corrected target or restored projection may enter the forecast. Score frozen, direct, live and four scale changes separately. Require relative L2 <=.20 and sign agreement >=.85 in each panel. Report the smallest tested source format passing every condition including cue differences. This is a sufficient format on these data, not a lower bound.",
    "528": "Subtract paired rotations before magnitude, require positive net signs in four blocks and exact paired signs p<.025/524288 against zero and both controls in all four wordings and both panels with one common sign. Compare absolute forecast errors directly against zero in both directions. 1280 cells x (37 effects x 6 + 15 precision pairs x 3 targets x 2)=399360 tails. Bootstrap 10000 draws resampling stems jointly across wordings.",
}


def columns(i):
    return [v[0] for v in CHANNELS.values()]


def history():
    five, six, middle = old.history()
    for a, b in old.pairs():
        check(
            frozenset(a[:5]) not in five and frozenset(a[1:5]) not in middle,
            "521 overlap",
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
        ref == json.loads((ROOT / "pivot-guava-inputs.json").read_bytes()),
        "521 reference",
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
