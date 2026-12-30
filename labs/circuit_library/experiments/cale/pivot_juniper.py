"""A split-sample channel screen with a matched penultimate-letter crossover."""

import hashlib
import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_larch as old
from experiments.cale.causal_stats import check

ROOT, PRIOR, FRAMES = old.ROOT, old.PRIOR, old.FRAMES
CAL, NATIVE, SWAPS, SOURCES, EDITS = (
    old.CAL,
    old.NATIVE,
    old.SWAPS,
    old.SOURCES,
    old.EDITS,
)
SEED = 292157
FAMILY = 32768
REFERENCE = "bc4698464693bb111ddedb1c34dcd363160d75b28637a4c64fa76ad4de50241e"
GROUPS = ("screen", "confirm", "reverse")
PICKS = (
    "first",
    "last",
    "joint",
    "first8",
    "last8",
    "joint8",
    "overlap",
    "first_only",
    "last_only",
)
STEPS = ("open", "omit", "act", "up", "plus", "minus")
CELLS = (
    "native",
    "product",
    "gate",
    "both",
    *(f"{a}.{b}" for a in PICKS for b in STEPS),
)
PATHS = ("both", "direct")
PLAN = {
    "seed": SEED,
    "version": 465,
    "reference": REFERENCE,
    "calibration": CAL,
    "groups": GROUPS,
    "frames": FRAMES,
    "sources": SOURCES,
    "cells": CELLS,
    "family": FAMILY,
    "465": "Separate 96 AC discovery stems and 96 confirmation stems. One B or D inside positions 2 through 4. In a third panel reuse the 96 confirmation prefixes of length four and transpose the final two letters of the C endpoint, keeping A as its new twin. Use only never-seen five/six-letter sets and middles, except intentional sharing within the matched test. Four wordings, first/last. The primary probe is +36 on axis AC of streams 0+2 at 38, keeping the entire 38 MLP native. Use the frozen 453 edit. Score S=C(original)-C(protected) only on C endings in the channel tests. No selection on correctness.",
    "screen": "Before evaluating confirmation interventions, collect all 512 one-product insertions and removals at 39 with original gate, gain, post-attention additive residual and routed branch. Both direct and attention inputs to the shared expert change. Rank only on screen C endpoints by the worst signed mean over four wordings and both interventions, positive for first and negative for last. Rank joint by minimum of those minima. Use FP64 output-row difference on batched BF16 mixer outputs only for ranking. Aggregate sums over 32 stems per worker before ranking, break ties by smaller channel index. Synchronize all three screen files. No candidate fitted on the other panels.",
    "466": "Confirm first, last and joint winners and their top eight, intersection and two set differences on the same independent stems. Keep the surrounding context native. Cross gate alone, all products alone, both and neither. For every candidate transfer its products alone or return them to native in a changed product vector. Also swap only its SiLU or up operands. Recompute with both 39 input edges and with changed direct residual alone, using both +36 and paired AC and each upstream perpendicular control. Verify shared matrix fingerprints and prefix, exact projection, no other logit changed, stored C-row undo and restore after product interventions.",
    "467": "Test signed open, removal, activation only, up only, their interaction, and activation minus up per set plus full product, outer gate alone/last and both. Require signed effect against zero, two absolute input rotations and two absolute row rotations. For each isolated opening require both rotations of its induced MLP write change, matched within .05 per worker and ending, for downstream specificity. For a common bidirectional channel require the identical selected index positive on first and negative on last, both insertion and removal, and downstream match at opening. Separate evidence for one cue only does not establish disjointness. Require the original 453 eligibility and protection gates on confirmation, and matched C row and upstream controls. Report both edges and direct separately. Only +36 with both edges is primary.",
    "468": "For C-ending confirmation and the matched reversed list, compare C minus the preceding symbol X (now the final symbol), raw margins, winners, edit failures and rescues at native inputs and on full +36. Compare last vs first order effects and protected vs half dose. Tabulate initial margins at <=0, (0,.5], (.5,1], (1,2] and >2, strict win to tie counted as loss. Test whether lost wins end with the penultimate symbol the strongest rival, and whether reading the changed order itself shifts C-X. Separate low event counts from no effects. No frequency claim from three previous errors.",
    "stats": "One-sided paired sign tests for both directions, discarding ties with p<.025/32768 and positive net in all four fixed consecutive blocks of 24. Never pool wordings or treat reversals as independent. Require all four wordings separately. Reconstruct the selection from raw screen aggregates, token hashes, and sign tests on confirmation. No exclusivity claims.",
}


@lru_cache(maxsize=1)
def history():
    five, six, mid = map(set, old.history())
    for pair in old.pairs():
        for word in pair:
            five.update([frozenset(word[:-1]), frozenset(word[1:])])
            six.add(frozenset(word))
            mid.add(frozenset(word[1:5]))
    check((len(five), len(six), len(mid)) == (37301, 19968, 2304), "previous universe")
    return frozenset(five), frozenset(six), frozenset(mid)


@lru_cache(maxsize=1)
def pairs():
    five, six, mid = map(set, history())
    rng = random.Random(SEED)
    alpha = "EFGHIJKLMNOPQRSTUVWXYZ"
    groups = [[], [], []]
    for i in (1, 0):
        pool = [(b, *v) for b in "BD" for v in itertools.combinations(alpha, 2)]
        rng.shuffle(pool)
        for z in pool:
            prefix = "".join(rng.sample(z, 3))
            for x in rng.sample(alpha, len(alpha)):
                if x in prefix:
                    continue
                tail = prefix + x
                if frozenset(tail) in mid:
                    continue
                for y in rng.sample(alpha, len(alpha)):
                    if y in tail:
                        continue
                    stem = y + prefix
                    keys = [stem + x + "A", stem + x + "C"]
                    if i == 1:
                        keys += [stem + "CA", stem + "C" + x]
                    w4 = {frozenset(w[1:5]) for w in keys}
                    w5 = {frozenset(q) for w in keys for q in (w[:-1], w[1:])}
                    w6 = {frozenset(w) for w in keys}
                    if not (
                        w4.isdisjoint(mid)
                        and w5.isdisjoint(five)
                        and w6.isdisjoint(six)
                    ):
                        continue
                    mid.update(w4)
                    five.update(w5)
                    six.update(w6)
                    order = rng.sample((0, 1), 2)
                    groups[i].append([keys[j] for j in order])
                    if i == 1:
                        groups[2].append([keys[2 + j] for j in order])
                    break
                else:
                    continue
                break
            if len(groups[i]) == 96:
                break
    check(all(len(g) == 96 for g in groups), "matched panels")
    return list(itertools.chain.from_iterable(groups))


def select(screens):
    check(
        len(screens) == 3 and all(len(rows) == 8 for rows in screens),
        "three disjoint workers",
    )
    worst = {}
    for cue, sign in enumerate((1, -1)):
        per = []
        for i in range(cue, 8, 2):
            for side in ("open", "remove"):
                cols = [rows[i][side] for rows in screens]
                check(all(len(x) == 512 for x in cols), "channel inventory")
                per.append([sign * sum(t) / 96 for t in zip(*cols, strict=True)])
        worst[("first", "last")[cue]] = list(map(min, zip(*per, strict=True)))
    worst["joint"] = list(map(min, zip(worst["first"], worst["last"], strict=True)))
    choices = {}
    for key, values in worst.items():
        order = sorted(range(512), key=lambda j: (-values[j], j))
        choices[key] = order[:1]
        choices[key + "8"] = order[:8]
    a, b = set(choices["first8"]), set(choices["last8"])
    choices.update(
        overlap=sorted(a & b), first_only=sorted(a - b), last_only=sorted(b - a)
    )
    return {"sets": {k: choices[k] for k in PICKS}, "worst": worst}


@lru_cache(maxsize=1)
def spec():
    check(
        hashlib.sha256((ROOT / "pivot-larch.json").read_bytes()).hexdigest()
        == REFERENCE,
        "reference",
    )
    return {
        "index": old.spec()["index"],
        "block": 0,
        "previous": lab_plan.digest(old.spec()),
        "plan": lab_plan.digest(PLAN),
        "pairs": lab_plan.digest(pairs()),
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2, allow_nan=False))
