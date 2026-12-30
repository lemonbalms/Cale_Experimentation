"""Freeze unseen lists, weight edits and the endpoint contrast before inference."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_plan as task
from experiments.cale import pivot_plane as prev
from experiments.cale.causal_stats import check

ROOT = prev.ROOT
FAMILIES = prev.FAMILIES
FRAMES = ("last", "paraphrase", "first")
TASK = (
    "From the list below, give the {} entry in the shown order. Respond with just one uppercase letter.",
    ("first", "last"),
)
ORIGINAL = prev.prev.S.PLAN["template"]
SEED = 281821
TENSOR = "model.language_model.layers.39.mlp.shared_expert.down_proj.weight"
N = 16
ARMS = (
    "clean",
    "matrix",
    "other_matrix",
    "output",
    "centered",
    "columns",
    "matched",
    "foreign",
    "union",
    "only",
    "zero",
    "restore",
)
PLAN = {
    "prior": prev.spec(),
    "seed": SEED,
    "families": FAMILIES,
    "frames": FRAMES,
    "instructions": [ORIGINAL, TASK],
    "weight": TENSOR,
    "k": N,
    "arms": ARMS,
    "sample": "Exclude earlier four-item sets, five-letter stems and sets through 378. Keep only the 32 training stems of 378. Draw two disjoint panels per ending alphabet, 96 new stems per panel. Use all four endings on each prefix with original last, paraphrased last, original first prompts. Count one observation per unordered stem. No postselection.",
    "capture": "Fixed grid and 64x64 tokens. Check 17-row rotation at all 40 layers and on scores. Check the raw BF16 shared output projection against the source tensor. Save private last-token inputs, shared output, routed result, gate, gains, residual and final state for exact replay. Compare repeated calibration to 378. Do not publish activations.",
    "fit": "Only use original last training rows. Center four mean shared outputs within family. Fit three orthogonal contrasts as in 378. For each input channel score the sum across the four letters of the centered channel mean times the dot of its output column with the centered shared output mean. Rank by signed score descending, ties by lower index. Keep 16. Match each with the nearest column norm outside the top 64 without replacement. Also use the other family top 16 unchanged.",
    "edits": "Recompute the exact last-token shared linear map from the cached input using BF16 weight copies. Remove the three-dimensional projection of W. Match a control projection on the other family's axes to the actual Frobenius change. Separately remove the same component from the clean output and repeat with training mean restored. Zero each set of 16 columns. Also remove and retain just the union of both sets, with no family routing. Restore W and verify shared vector, final state and strict scores exactly. Report matrix and output displacement separately.",
    "endpoint": "For every frame compute loss of the last letter relative to its three alternatives and of the requested letter relative to its strongest competitor in the full vocabulary. Compare last vs first cue on the same stem. Count strict wins, ties, gains and losses separately. Neither the cue control nor a score drop alone proves a channel decides the answer.",
    "tests": "Use native eligibility per ending for both last prompts as in 378. First cue requires >=80/96 correct per ending, >=17/24 and positive requested gap in each block. Matrix claim requires positive last relative loss and requested gap loss, both larger than the other projection. Column claim requires both losses positive and larger than norm-matched control and foreign columns. Require actual matrix Frobenius mismatch <=3% for each matched comparison. Foreign is unscaled and descriptive in magnitude. Union removal and retention versus zero shared output are separate. Role selectivity requires a greater last relative loss under each last cue than first, plus the same difference after subtracting the matched control. No significance claims from untested quantities.",
    "gates": "Require both panels, both alphabets and both last instructions for generalization. Report each independently. For a criterion require all four blocks positive and the two stratified one-sided 1.2M bootstrap lower bounds >0 (.025/512). No reselecting groups or rescaling from scores. Never infer storage from equality of a linear operation and an output projection.",
}


def history():
    seen, used = prev.prev.inventory()
    for group in [*prev.prev.panels(), *prev.panels()[1:]]:
        for quartet in group:
            seen.add(frozenset(quartet[0][:4]))
            used.update(map(frozenset, quartet))
    check((len(seen), len(used)) == (13077, 20416), "history")
    return seen, used


@lru_cache(maxsize=1)
def panels():
    rng = random.Random(SEED)
    seen, used = history()
    groups = []
    for family in FAMILIES:
        pool = [
            t
            for t in itertools.combinations(task.ABC, 4)
            if set(t).isdisjoint(family)
            and frozenset(t) not in seen
            and all(frozenset((*t, c)) not in used for c in family)
        ]
        check(len(pool) >= 192, "remaining sets")
        panel = []
        for t in rng.sample(pool, 192):
            stem = "".join(rng.sample(t, 4))
            row = [stem + c for c in rng.sample(family, 4)]
            seen.add(frozenset(t))
            used.update(map(frozenset, row))
            panel.append(row)
        groups.extend([panel[:96], panel[96:]])
    return groups


def layout(job):
    check(job in (0, 1, 2), "job")
    train = prev.panels()[0]
    groups = panels()
    # 6 training batches and 2 per family, panel and instruction.
    rows = [("train", 0, train)]
    rows += [
        (frame, i, group[job::3]) for i, group in enumerate(groups) for frame in FRAMES
    ]
    return [
        {
            "frame": frame,
            "group": i,
            "words": [w for row in quartets[j : j + 16] for w in row],
        }
        for frame, i, quartets in rows
        for j in range(0, len(quartets), 16)
    ]


def encode(tok, batches):
    original = prev.prev.S.encode(tok, sorted({w for b in batches for w in b["words"]}))
    changed = task.encode(tok, "ABCDE", (TASK,))[1]
    first = task.encode(tok, "ABCDE", (ORIGINAL,))[0]
    ref = task.encode(tok, "ABCDE", (ORIGINAL,))[1]
    check(
        len(first) == len(changed) == 64
        and sum(x != y for x, y in zip(ref, first, strict=True)) == 1
        and ref != changed,
        "cue",
    )
    output = []
    for b in batches:
        frame = b["frame"]
        if frame in ("train", "last"):
            output.append([original[w] for w in b["words"]])
            continue
        seq = []
        for w in b["words"]:
            target = first.copy() if frame == "first" else changed.copy()
            target[43:56:3] = [ord(c) - 33 for c in w]
            token = task.encode(tok, w, (ORIGINAL if frame == "first" else TASK,))[
                0 if frame == "first" else 1
            ]
            check(token == target and token[43:] == original[w][43:], "tokens")
            seq.append(token)
        output.append(seq)
    return output


def spec():
    return {
        "plan": lab_plan.digest(PLAN),
        "rows": lab_plan.digest(panels()),
        "workers": [lab_plan.digest(layout(i)) for i in range(3)],
        "index": prev.spec()["index"],
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
