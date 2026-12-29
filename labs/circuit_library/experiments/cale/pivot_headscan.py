"""273 discovery. Isolate and remove every output head on the validated tail route."""

import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_timing as previous
from experiments.cale.causal_stats import check

ROOT = previous.ROOT
f = previous.f
LAYERS = previous.LATE
HEADS = {i: 32 if i in f.edge.LINEAR else 16 for i in LAYERS}
ALL = tuple((i, h) for i in LAYERS for h in range(HEADS[i]))
WIDTH = 11
BLOCKS = tuple(
    tuple(ALL[j : j + WIDTH]) + (None,) * max(0, j + WIDTH - len(ALL))
    for j in range(0, len(ALL), WIDTH)
)
WORDS = tuple(w for group in f.edge.panels() for w in group[:3])
ARMS = (
    f.edge.r.old.TAGS
    + ("full.add", "full.cut")
    + tuple(f"{op}.{slot}" for slot in range(WIDTH) for op in ("add", "cut"))
)
I = {k: i for i, k in enumerate(ARMS)}
PROMPTS = previous.PROMPTS
T = 1
PREREQUISITE = "tail1.1"
PLAN = {
    "parent": lab_plan.digest(previous.PLAN),
    "trigger": PREREQUISITE,
    "lists": WORDS,
    "heads": HEADS,
    "blocks": BLOCKS,
    "arms": ARMS,
    "target_direction": T,
    "design": "Exploration only. Require both 271 and 272 to pass T with E on for right-to-left in both templates. Reuse first three 265 and first three 266 lists, both prompts. Same unpadded batch for each group of eleven heads. Reuse 15 exchange, keep E through 19, restore prefix at 27. Primary direction right to left. Report left to right separately. Never filter list failures.",
    "intervention": "For each head at each of 20..27, in the seven trailing positions only, rerun attention replacing the last eight prefix inputs. Use changed preprojection columns for that one head in a closed background (100), or native preprojection columns for that head in an open background (111). Keep all other components from the recipient branch. Each output projection follows its native normalization and gate. Compare using within-block controls. Full rerun tail only gives 101 or 110. Empty slots exactly reconstruct 100 and 111. Recheck the other positions and the reference rows.",
    "selection": "For each of the 224 heads report full-vocabulary wins, target gap and opposite-minus-original logits. Average the paired logit gain from adding, plus the paired loss from cutting, divided by two, across six lists per prompt. Rank by the worse prompt for right-to-left. Choose two heads per layer with ties by lower head index. Record all values and signs even when negative. Do not grant a sufficiency verdict in this sample.",
    "controls": "For each selected head within its layer pick the unused unselected head closest by sum of squared log ratios of preprojection change RMS in add and cut for right-to-left and output-column Frobenius norm, tie by lower index. Reserve a second disjoint comparison group by a seeded uniform permutation within layer. Seed 280679. Energy comparisons on the same discovery prompts only. The two groups require fresh causal validation.",
    "limits": "These manipulate only the messages entering frozen output projections. They do not erase the heads or measure general parameter necessity.",
}


def require_trigger(record):
    check(
        record["plan"] == PLAN["parent"]
        and record["across_templates"][PREREQUISITE]
        and all(
            record["cohorts"][g]["verdict"][f"{label}.{PREREQUISITE}"]
            for g in previous.GROUPS
            for label in PROMPTS
        ),
        "timing prerequisite",
    )


def inputs():
    obj = f.inputs_for("headscan", PLAN, (WORDS, WORDS))
    check(len(obj["meta"]) == 2, "metadata")
    return obj


def tasks(job):
    return [
        (j, w, b) for j in range(2) for w in WORDS[job::3] for b in range(len(BLOCKS))
    ]


def metadata(job):
    return {
        "job": job,
        "plan": lab_plan.digest(PLAN),
        "inputs": lab_plan.digest(inputs()),
        "order": [[j, w, b] for j, w, b in tasks(job)],
    }


def replay_pairs(b, i):
    yield "undo", "clean"
    for j, head in enumerate(BLOCKS[b]):
        if head is None or i < head[0]:
            yield f"add.{j}", "post19"
            yield f"cut.{j}", "post27"


def schedule(i, b):
    return tuple(
        (item[1],) if item is not None and item[0] == i else () for item in BLOCKS[b]
    )


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        _, meta = f.prepare_for(
            preflight.check_tokenizer(Path(sys.argv[1])), PLAN, (WORDS, WORDS)
        )
    print(json.dumps(meta, indent=2))
