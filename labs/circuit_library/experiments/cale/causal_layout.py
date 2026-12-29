"""Disentangle answer letters and values under a paired, counterbalanced permutation."""

import random

from experiments.cale import causal_trace_plan as t
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

NAME = "layout-trace-2"
SEED = 280036
N = 48
GROUPS = t.GROUPS
ARMS = (
    "base",
    "suffix",
    "question",
    "options",
    "last",
    "cross",
    "layout",
    "early_question",
    "early_options",
)
RULES = {
    "revision": preflight.REVISION,
    "seed": SEED,
    "lists": N,
    "arms": list(ARMS),
    "layout": "Two arrangements. In the second, both tested values move to the two distractor labels. All four option positions change. Both directions within each layout.",
    "cut": "After layer 27, suffix begins after index digit. Question stops immediately before first different option token. Options includes all remaining positions. Last is just the readout token. Early arms use cut 19.",
    "primary": "On cross-layout opposite-index suffix transfer, compare logit of donor value in recipient layout with logit of donor letter, after subtracting this contrast before intervention. Positive favors value, negative favors letter. Also require same sign after intervention in absolute scores and same sign in each index direction. Report 95% list-cluster bootstrap; require interval exclude zero in both code and language.",
    "checks": "Report unadjusted choices across all rows; also show count where source correctly solved both layouts and both indices. Compare cross-layout same-index transfer, suffix, question, options, last and unused-digit controls. Site splits are descriptive. Do not claim intrinsic representation or stored skill.",
    "draws": 10000,
}


def items(seed=SEED):
    rng = random.Random(seed)
    data = []
    old = {r["question"] for r in t.prompts()}
    for block in range(N):
        v = [10 * ten + rng.randrange(10) for ten in rng.sample(range(1, 10), 4)]
        # Two unrelated distractors for each of the two target positions.
        a = block % 4
        b = (a + 1 + (block // 4) % 3) % 4
        c, d = rng.sample(sorted(set(range(4)) - {a, b}), 2)
        for g in GROUPS:
            for layout, perm in enumerate(((a, b, c, d), (c, d, a, b))):
                options = [""] * 4
                for position, value in zip(perm, reversed(v), strict=True):
                    options[position] = str(value)
                for j in range(2):
                    k = j + 1
                    if g == "position":
                        question = f"From the right, counting the last element as 1, what is element {k} of {v}?"
                    elif g == "code":
                        question = f"arr = {v}\nprint(arr[-{k}])"
                    else:
                        question = f"arr = {v}\nunused = {k}\nprint(arr[-1])"
                    check(question not in old, "previous question")
                    data.append(
                        {
                            "id": f"layout-{block:02}-{g}-{layout}-{j}",
                            "question": question,
                            "options": options,
                            "gold": perm[0] if g == "ignored" else perm[j],
                            "group": g,
                            "block": block,
                            "layout": layout,
                            "index": j,
                        }
                    )
    check(len({r["question"] for r in data}) == N * 2 * len(GROUPS), "question reuse")
    return data


def contract():
    return RULES | {"rows": lab_plan.digest(items())}


def bounds(seqs):
    check(len(seqs) == 4 and len(set(map(len, seqs))) == 1, "layout length mismatch")

    def diff(i, j):
        return [
            k for k, (u, v) in enumerate(zip(seqs[i], seqs[j], strict=True)) if u != v
        ]

    a = diff(0, 1)
    opts = diff(0, 2)
    check(
        len(a) == 1
        and a == diff(2, 3)
        and opts
        and opts == diff(1, 3)
        and a[0] + 1 < opts[0],
        "layout boundary mismatch",
    )
    return a[0], opts[0]
