"""Preregister precision interventions and residual forecasts on independent stems."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_kiwi as old
from experiments.cale.causal_stats import check

ROOT, PRIOR, FRAMES = old.ROOT, old.PRIOR, old.FRAMES
PANELS, NULLS, MASKS = old.PANELS, old.NULLS, (0, 13)
ARMS, FULL, NATIVE = old.ARMS, old.FULL, old.NATIVE

SEED = 730513
FAMILY = 65536
CHANNELS = old.CHANNELS
MATRICES = ("original", "raw", "static", *NULLS)
STAGES = ("projection", "write", "mix", "head")
CHAIN = (15, 14, 12, 8, 0)
SINGLE = (1, 2, 4, 8)
# Positive votes when the left absolute error is smaller than the right.
PAIRS = {
    **{
        f"head_vs_{s}": (8, m)
        for m, s in zip((0, 1, 2, 4), ("native", *STAGES[:3]), strict=True)
    },
    **{
        f"only_head_low_vs_{s}": (15 - m, 7)
        for s, m in zip(STAGES[:3], (1, 2, 4), strict=True)
    },
    "round_vs_linear": ("round", 0),
    "exact_vs_round": ("exact", "round"),
    "head_vs_live_head": (8, "live_head"),
}
PLAN = {
    "index": 513,
    "seed": SEED,
    "family": FAMILY,
    "frames": FRAMES,
    "panels": PANELS,
    "channels": CHANNELS,
    "matrices": MATRICES,
    "stages": STAGES,
    "chain": CHAIN,
    "tests": PAIRS,
    "513": "Repeat both 39 shared channels on all four new 96-list panels with historical exclusions through 512. No screening. Same incoming switch of streams 0,2,3 with host attention, host background and scalar restoration as 509. Test original, raw axis removal, normalization-only axis removal, opposite equal-length orthogonal changes to raw. Require 509 column geometry, complete block and undo, full native source and host vocabulary equality, and matched peer and matrix checks. Both natural and frozen gate reads.",
    "514": "Hold the shared sigmoid, gains, native switched inverse RMS and final gate fixed per matrix. For both endpoints cross all 16 precision settings for projection, residual write, final blend and vocabulary output. Set bits indicate FP64 arithmetic on stored inputs for that stage including its output. At a native stage restore native input dtype before the operation. Compute both decoder rows on high reads. Check the all-high response against reverse scalar transport and the all-native read against original full-grid BF16 endpoints. Replay the native route after all interventions. Decompose signed error by cumulative native replacement, split final output rounding from dot-product error by casting the exact two scores. Report RMS increments and 24-order squared-error allocations descriptively.",
    "515": "Predict that the final head is the dominant single precision rescue on raw-cut 116: replacing only its arithmetic and output reduces absolute error vs native and vs each single earlier upgrade on all eight last wordings per ending. Also require relative RMS error <=.20 and sign agreement >=.85 in each last panel and ending for recovery, using each read as the denominator with nonzero observed power. Report fixed-denominator RMS too. Require the sole native head among high stages to produce larger errors than any other sole native stage for isolated sufficiency. Original, 129, static, rotations, first cues and off-pair comparisons check scope. Non-replication is inconclusive.",
    "516": "For unchanged native BF16 read estimate the two restored scores from the exact dot products at the switched mixed source plus separate transported row changes. Cast each to BF16 and subtract the same native source. Contrast absolute errors vs unrounded transport, and vs rounding observed exact mixed endpoints as a diagnostic ceiling. Also compare frozen head-only and live head-only vs the all-high frozen response. Use exact two-sided inventory of one-sided sign tests against zero on 96 stems, four 24-list blocks with positive balance, p<.025/65536 in each of four wordings and two panels, native eligibility per 509. 32 frames x 2 endings x 2 channels x 5 matrices x 10 tests x 2 signs = 12800 tails. Bootstrap lists, retaining wordings, 10000 draws. Distinguish numerical prediction from task accuracy.",
}


def columns(i):
    return [v[0] for v in CHANNELS.values()]


def history():
    five, six, middle = old.history()
    for a, b in old.pairs():
        check(
            frozenset(a[:5]) not in five and frozenset(a[1:5]) not in middle,
            "509 overlap",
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
        ref == json.loads((ROOT / "pivot-kiwi-inputs.json").read_bytes()),
        "509 reference",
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
