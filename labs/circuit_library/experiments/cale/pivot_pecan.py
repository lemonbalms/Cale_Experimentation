"""Preregister a rank-one bypass exchange and its native vocabulary reader."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_quince as old
from experiments.cale.causal_stats import check

ROOT, PRIOR, FRAMES = old.ROOT, old.PRIOR, old.FRAMES
PANELS, NULLS, MASKS = old.PANELS, old.NULLS, old.MASKS
ARMS, FULL, NATIVE = old.ARMS, old.FULL, old.NATIVE
SEED = 712533
COLUMNS = {"AC": 129, "BD": 116}
PATHS = {
    "core": "02",
    "zero": "0",
    "two": "2",
    "three": "3",
    "plus3": "023",
    "rest": "023",
    "full": "023",
    "cut": "02",
}
MIXED = ("core", "full")
CORNERS = ("skip", "write", "joint")
VARIANTS = ("actual", *NULLS)
STATES = ("host", "skip", "joint", "m1")
METRICS = ("strict", "margin", "peer", "gap", "follow")
FAMILY = 524288
# 8 input edits, 2 sets of mixer crosses, 2 reader experiments.
TAILS = 32 * 2 * (8 * 4 + 2 * 7 + 2 * 7) * len(METRICS) * 6
PLAN = {
    "index": 533,
    "seed": SEED,
    "frames": FRAMES,
    "panels": PANELS,
    "masks": MASKS,
    "paths": PATHS,
    "mixed": MIXED,
    "corners": CORNERS,
    "states": STATES,
    "variants": VARIANTS,
    "metrics": METRICS,
    "family": FAMILY,
    "tails": TAILS,
    "533": "New 4x96 stem pairs. Same split and exclusions as 529 through 532. Report suffix overlap. Hold layer 39 attention and prefix. Move input streams 023 between paired endings. Predict strict native decisions follow the residual donor in all four corners on last cues (host, peer, host, peer for original, skip, write, joint). Require host all four for first-cue retention. Contrast last-cue four-way adherence against each rotation and zero. No selection on baseline.",
    "534": "Use frozen pair-specific 414 direction restricted to 02 at the input to 39. Project the 023 difference on it. Compare the projection, its 0 and 2 pieces separately, whole 3, projection plus 3, remainder and 023. Also remove projection from 023 (cut) and compare with both rotations FROM 023. Test raw effects on each corner and strict four-way adherence. Sufficiency requires peer gains and truth losses on skip and joint. Cut predicts opposite. No claim of necessity from insertion.",
    "535": "For projection and 023 on skip, cross the value, inverse RMS and sigmoid gate at all 8 vertices. Predict value transfer. Require same paired wins for value alone as for complete skip to claim transfer. Separately remove the corresponding 420 direction (unit sum of individually normalized streams 0 and 2) from the two output rows. Compare host, skip, joint and value alone before/after erase, and change in each shifted-minus-host effect. Require paired attenuation and unchanged host decisions for selective blocking. Restore original rows from disk and check full vocabulary exactly.",
    "536": "For each ending and cue contrast signed effects against zero and absolute effects of both adjacent-coordinate quarter turns. Test both signs, p<.025/524288, positive net votes per consecutive 24 stems, 525 eligibility, same sign in all four wordings and both panels, both endings for a pair. Match lengths within 5% and abs cosine <=.05 over each worker and ending by stream and total, allow zero only outside changed streams. Match joint parameter displacement by pair. Strict means top1 above runner-up. Report descriptive ties, native IDs, peer and host. Bootstrap paired 96 stems per panel preserving wordings and endings. No boundary selection or inference on failures.",
}


def history():
    five, six, middle = old.history()
    for a, b in old.pairs():
        check(
            frozenset(a[:5]) not in five and frozenset(a[1:5]) not in middle,
            "529 overlap",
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
        ref == json.loads((ROOT / "pivot-quince-inputs.json").read_bytes()),
        "529 reference",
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
