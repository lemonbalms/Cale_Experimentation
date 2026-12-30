"""Preregister three-way bypass exchange, conditional interventions and reader tests."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_pecan as old
from experiments.cale.causal_stats import check

ROOT, PRIOR, FRAMES = old.ROOT, old.PRIOR, old.FRAMES
PANELS, NULLS, MASKS = old.PANELS, old.NULLS, old.MASKS
ARMS, FULL, NATIVE = old.ARMS, old.FULL, old.NATIVE
SEED = 970537
# P and R are orthogonal before native rounding. T is the entire third stream.
LABELS = ("H", "P", "T", "PT", "R", "PR", "TR", "PTR", "PS", "PU", "PRS", "PRU")
CORNERS = ("skip", "write", "joint")
MIXED = ("P", "PT", "PR", "PTR")
FAMILY = 524288
METRICS = ("strict", "margin", "peer", "gap", "follow")
VARIANTS = ("actual", *NULLS)
EDGES = {}
for bit, part in [(1, "P"), (2, "T"), (4, "R")]:
    for i in range(8):
        if not i & bit:
            a, b = LABELS[i], LABELS[i + bit]
            EDGES[a + "_" + b] = (a, b, part)
            EDGES[b + "_" + a] = (b, a, part)
# S is the frozen 414 projection of T. U is its complement.
for a in ("P", "PR"):
    b = "PT" if a == "P" else "PTR"
    for k in ("S", "U"):
        EDGES[a + "_" + a + k] = (a, a + k, k)
        EDGES[b + "_" + a + k] = (b, a + k, "U" if k == "S" else "S")
INTERACTIONS = {
    "T_given_P": ("P_PT", "H_T"),
    "T_given_PR": ("PR_PTR", "R_TR"),
    "R_given_PT": ("PT_PTR", "P_PR"),
    "R_given_T": ("T_TR", "H_R"),
    "T_over_R": ("P_PT", "P_PR"),
    "T_loss_over_R": ("PTR_PR", "PTR_PT"),
}
MIX = (1, 3, 5, 7)
MIX_EDGES = tuple((i, j) for i in MIX for j in MIX if i ^ j in (2, 4))
READER = ("host", "P", "PT", "PR", "PTR")
TAILS = (
    32
    * 2
    * 6
    * len(METRICS)
    * (
        4 * (len(EDGES) + len(INTERACTIONS))
        + len(MIXED) * len(MIX_EDGES)
        + 2 * len(READER)
        - 1
    )
)
PLAN = {
    "index": 537,
    "seed": SEED,
    "frames": FRAMES,
    "panels": PANELS,
    "masks": MASKS,
    "labels": LABELS,
    "edges": EDGES,
    "interactions": INTERACTIONS,
    "mix": MIX_EDGES,
    "reader": READER,
    "metrics": METRICS,
    "variants": VARIANTS,
    "tails": TAILS,
    "family": FAMILY,
    "537": "New stems excluding earlier first five, middle four and six sets through 536. Report suffix overlap. Repeat 533 eligibility, attention clamp and strict four-corner pattern with both cues on 96 stems per panel. At layer 39 P is the fixed pair-specific 414 projection of donor difference in streams 02. R is the rest of 02, T the full stream 3. Cross all eight states. Test each insertion and removal at fixed other factors, against two quarter-turns from the same starting point. Predict T added to P improves C to A and removing T from PT reverses this. Also test R with P and PT, both directions. Require gains on strict four-corner pattern and skip peer for choice, gap for score only. Report first cue preservation and both endings separately.",
    "538": "Discriminate a second projected feature S on stream 3 from its complement U, using the same frozen 414 vector restricted to 3. Insert each at P and PR, remove each from PT and PTR. Require both addition and inverse removal to claim replication. Test all registered edge differences by subtracting changes including aligned signed controls. Compare T and R at their natural magnitudes, never as equal dose. No tie counted as a strict win.",
    "539": "On skip for P,PT,PR,PTR hold the exchanged value fixed, independently add and remove RMS scale and gate. Compare all four directed pairs both ways against quarter turns of the realized mixed displacement. Count exhaustive equalities of value vs full peer wins, whether each singleton recovers the full decision or both are needed. Report counts on all items and descriptive partitions of disagreements only. For a causal score claim require opposite signed insertion and removal beyond controls. No selection of difficult frames.",
    "540": "Test a distinct permanent parameter candidate: remove the projection of the paired output-row difference on the normalized 414 stream-3 direction, preserving the row mean before rounding. Restore from disk and check all logits. Compare on host and four skip states. Test changes and host-subtracted changes. Require unchanged host winner on every item plus attenuated peer transfer for selectivity. 525 native eligibility and 533 controls. Match displacement per ending/worker within 5 percent and absolute cosine <=.05 for pooled and affected input streams separately, mixed vector or paired rows. Compare each signed effect against zero and both absolute control effects. Positive net votes per block of 24 and exact p<.025/524288, four wordings and two panels per ending. Both endings for pair claims. Bootstrap whole stems within panels. No refitting or data-dependent gates.",
}


def history():
    five, six, middle = old.history()
    for a, b in old.pairs():
        check(
            frozenset(a[:5]) not in five and frozenset(a[1:5]) not in middle,
            "533 overlap",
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
        ref == json.loads((ROOT / "pivot-pecan-inputs.json").read_bytes()),
        "533 reference",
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
