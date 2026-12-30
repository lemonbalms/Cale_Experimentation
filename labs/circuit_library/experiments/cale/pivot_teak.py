"""Register cross-letter interventions on exact shared product and weight paths."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_palm as old
from experiments.cale.causal_stats import check

ROOT, PRIOR, FRAMES = old.ROOT, old.PRIOR, old.FRAMES
ARMS, FULL, NATIVE = old.ARMS, old.FULL, old.NATIVE
METRICS = old.METRICS
SEED = 297601
FAMILY = 131072
PANELS = ("screen", "AC1", "AC2", "BD1", "BD2")
SETS = ("one", "eight", "wide", "match")
EDITS = ("cut", "axis")
NULLS = ("plus", "minus")
EDGES = {
    "open": ("start", "only"),
    "block": ("except", "end"),
    "act": ("start", "act"),
    "up": ("start", "up"),
    "actLast": ("up", "only"),
    "upLast": ("act", "only"),
}
COMPETE = ("open", "block", "cut.change", "axis.change")
PLAN = {
    "index": 489,
    "panels": PANELS,
    "seed": SEED,
    "family": FAMILY,
    "frames": FRAMES,
    "sets": SETS,
    "edits": EDITS,
    "edges": EDGES,
    "compete": COMPETE,
    "metrics": METRICS,
    "489": "Use the original first screen from 481 only. Rank 512 shared products by the sum of signed natural host minus peer changes, times the host shared sigmoid gate and the output column projection onto the fixed unit decoder A minus C. Sign positive for an A host and negative for C. Four last questions, both directions and all workers, descending totals then ascending id. Freeze top 1, 8, 32 and a greedy nearest relative column-norm match for each of eight outside top 32 without replacement, ties by id. No held-out data in selection. AC and BD each have two new panels of 96 independent lists. Apply identical frozen sets and the same AC axis to both.",
    "490": "Score toward the host ending. At the final token start from the actual peer shared product and end at the actual host product. Hold the host direct sum fixed. Use remaining MLP components from the host (native) or peer (bridge). For last AC only also move the peer toward the host with the 485 paired projection at the 39 input, holding peer attention and other MLP factors at peer values. Use this projected direct sum and projected product as the endpoint. Use recorded states directly for all natural exchanges including first questions. Check original 481 screen, exact native and peer forward, matrix and order, prefix, undo. Open the subset alone, restore from its complement, and exchange the SiLU or linear operand both first and last. Require exact product reconstructions and both edge directions for a component claim. Two opposite rotations of every actual hidden displacement, from that edge's start.",
    "491": "On detached BF16 shared output matrices, zero selected columns or remove their component on the frozen unit AC decoder contrast. Compare to adding or subtracting the 90-degree rotation of the removed matrix by adjacent output rows. Replay both endpoints. Require exact cancellation of within-set swaps with zero columns. Restore original columns and recompute. Verify native shared input row ablations of gate and up separately equal the output cut. Compare unedited minus edited change and unedited minus edited final level. Report initial shift separately. Require relative norm and absolute cosine errors at most .05, axis residual ratio at most .05. Require geometry for every reported claim.",
    "492": "For last score own vs other ending, own margin over all competitors and strictly positive win. For first score the same oriented pair gap but margin and win on the unchanged first letter. Eligibility and pooled worker by ending rotation criteria as in 485, projection rounding <=.05 for AC axis context only. 72 held-out contexts x 2 letters x 3 metrics x 2 signs x (41 effects x 3 rivals + 4 additional eight vs absolute matched effects) = 109728 one-sided tails. Each sign must beat zero and both absolute rotations, and when specified the matched absolute change, p<.025/131072 ignoring ties, positive net within each 24-stem block. Require all four wordings and both same-letter panels separately. No cross-letter claim unless both AC and BD pass. Resample lists 10000 times with all wordings together for descriptive intervals.",
}


def contexts(i):
    return (
        ("native", "bridge", "axis") if 8 <= i < 24 and i % 2 else ("native", "bridge")
    )


def select(totals, norms):
    check(len(totals) == len(norms) == 512 and min(norms) > 0, "shared columns")
    wide = sorted(range(512), key=lambda j: (-totals[j], j))[:32]
    remaining = set(range(512)) - set(wide)
    match = []
    for k in wide[:8]:
        m = min(remaining, key=lambda j: (abs(norms[j] - norms[k]) / norms[k], j))
        remaining.remove(m)
        match.append(m)
    return {"one": wide[:1], "eight": wide[:8], "wide": wide, "match": match}


def remember(seen, pair):
    five, six, mid = seen
    a, b = pair
    f = {frozenset(x) for w in pair for x in (w[1:], w[:-1])}
    s = {frozenset(w) for w in pair}
    m = frozenset(a[1:5])
    check(
        a[:-1] == b[:-1]
        and len(f) == 3
        and len(s) == 2
        and all(len(x) == 6 for x in s),
        "aligned",
    )
    if m in mid or not five.isdisjoint(f) or not six.isdisjoint(s):
        return False
    five.update(f)
    six.update(s)
    mid.add(m)
    return True


def history():
    seen = tuple(map(set, old.old.capacity.p.history()))
    # The last 96 entries in 477 replay 469, already in the historical sets.
    first = old.old.old.pairs()
    check(first[192:] == old.old.capacity.p.old.pairs()[:96], "477 replay")
    for pair in first[:192] + old.old.pairs() + old.pairs()[96:]:
        check(remember(seen, pair), "history")
    return seen


@lru_cache(maxsize=1)
def pairs():
    seen = history()
    rng = random.Random(SEED)
    rows = list(old.pairs()[:96])
    for v in list(old.old.capacity.candidates())[480:672]:
        check(remember(seen, v), "AC reuse")
        rows.append(rng.sample(v, 2))
    alphabet = "EFGHIJKLMNOPQRSTUVWXYZ"
    pool = [(m, *k) for m in "AC" for k in itertools.combinations(alphabet, 3)]
    rng.shuffle(pool)
    for seq in pool:
        if len(rows) == 480:
            break
        if frozenset(seq) in seen[2]:
            continue
        v = rng.sample(seq, 4)
        if v[-1] in "AC":
            v[0], v[-1] = v[-1], v[0]
        for first in rng.sample(alphabet, len(alphabet)):
            if first in v:
                continue
            pair = [first + "".join(v) + c for c in "BD"]
            if remember(seen, pair):
                rows.append(rng.sample(pair, 2))
                break
    check(len(rows) == 480, "five panels")
    return rows


@lru_cache(maxsize=1)
def spec():
    ref = old.spec()
    check(
        ref == json.loads((ROOT / "pivot-palm-inputs.json").read_bytes()),
        "485 reference",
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
