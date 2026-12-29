"""320/321. Which list supplies the answer when the -2 write comes from elsewhere?"""

import hashlib
import json
import random
import sys
from contextlib import redirect_stdout
from pathlib import Path

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_order as order
from experiments.cale.causal_stats import check

ROOT = order.ROOT
GROUPS = ("320", "321")
SEEDS = (281527, 281531)
FORMATS = ("copy", "koA")
OPS = ("within", "foreign", "same", "delta")
ARMS = (
    "clean",
    *(op + "." + way for op in OPS for way in ("swap", "move", "rotate")),
    "negative",
    "undo.foreign",
    "undo.delta",
)
I = {k: i for i, k in enumerate(ARMS)}
REPAIRS = ("undo.foreign", "undo.delta")
LAYERS = order.prior.LINEAR
FAMILY = 4096
PAST = order.PAST + order.panels()


def panels():
    pool = order.available(PAST)
    out = []
    for seed in SEEDS:
        rng = random.Random(seed)
        rng.shuffle(pool)
        batch = []
        for _ in range(96):
            a = pool.pop()
            ix = next(i for i, w in enumerate(pool) if set(a).isdisjoint(w))
            b = pool.pop(ix)
            batch.append(["".join(rng.sample(w, 4)) for w in (a, b)])
        out.append(batch)
    return out


PLAN = {
    "parent": lab_plan.digest(order.PLAN),
    "eligible_report": "13a55e258d8f49cee3295cb5455e7ab8f3cfe0e4d5f2058292286039df8d897b",
    "groups": GROUPS,
    "seeds": SEEDS,
    "pairs": panels(),
    "formats": FORMATS,
    "arms": ARMS,
    "layers": LAYERS,
    "selection": "318/319 selected English copy. No code format qualified. The paired Korean A+B condition did not qualify. Record Korean A separately as a new, prospective exploratory comparison with the passing English format. Never count that as success of A+B.",
    "question": "Does the -3 to -2 pathway transport position across completely disjoint letter sets, the source letter itself, both, or neither? Predict opposite recipient choices for position transport and the donor opposite character for copying. Never treat a loss without a destination as transfer.",
    "rows": "96 disjoint pairs in each independent cohort. Score both roles and instructions separately. Each pair is one sampling unit. Groups of 24 by fixed generation order. Up to exit 31 natural unpadded batches of 32 lists x 2 directions per role, then replicate each two-list state into 16 conditions, 64 rows. Run the 64 natural rows separately through the remaining layers too. Gate both layouts, all roles and directions per format. Audit layout sensitivity and require positive effects against both baselines.",
    "intervention": "In the six linear layers assign prefilter V at -3 from the unedited within-pair row. Within uses own list opposite, foreign uses other list opposite, same uses other list same cue, delta uses own clean plus foreign minus same in float32 then rounded, negative reverses that difference. Pass only -2 postactivation V and let history evolve fully. For each primary swap move the same local prefilter difference to -4 or rotate the postactivation change by a quarter turn. Match postactivation norm to 3% with observed BF16 values, rotation absolute cosine <.03. Verify zero effect of the -3 exchange on -2 with the lag removed. Compare independent restored weights and exact downstream replays of both foreign and delta after local undo.",
    "contrasts": "For own correct loss, own opposite gain, foreign opposite gain and foreign same gain, compute change vs clean and natural, and over better control per item, for each primary arm. For foreign and delta also compare to same and both same controls (itemwise strongest), to negative, and own opposite gain minus foreign opposite gain in both directions. Scores are strict whole-vocabulary wins and margin against the strongest rival. Require every stratum positive and one-sided .025/4096 adjusted lower bound positive for each comparison, convolved discrete and both independent 1.2M margin draws. Two cohorts tested separately, no dropped pairs.",
    "criteria": "Require original within transfer (loss and own opposite gain vs both baselines and matched controls) for a recipient-path interpretation. A transferable position must show both loss and own opposite gain over both baselines and own controls plus own opposite gain over same with its controls. Copy instead tests the foreign opposite gain. Delta must also beat negative on the selected gain. Require extra direct preference for dominance. Claim only per named format, direction, intervention and both reciprocal roles on both cohorts. No invariant storage claim.",
}


def selection():
    path = ROOT / "pivot-order.json"
    check(
        hashlib.sha256(path.read_bytes()).hexdigest() == PLAN["eligible_report"]
        and preflight.read(path)["eligible"] == list(FORMATS),
        "eligibility",
    )


def inputs(tok):
    selection()
    seqs = {}
    meta = {}
    for k in FORMATS:
        words = [w for groups in panels() for pair in groups for w in pair]
        seqs[k], meta[k] = order.prepare(tok, words, order.CONDITIONS[k])
    return seqs, {"plan": lab_plan.digest(PLAN), "meta": meta}


def frozen():
    meta = preflight.read(ROOT / "pivot-foreign-inputs.json")
    check(meta["plan"] == lab_plan.digest(PLAN), "paired plan")
    return meta


def metadata(job):
    check(job in range(3), "job")
    return {
        "job": job,
        "input": lab_plan.digest(frozen()),
        "plan": lab_plan.digest(PLAN),
        "pairs": [w[job::3] for w in panels()],
        "formats": list(FORMATS),
        "arms": list(ARMS),
    }


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        _, m = inputs(preflight.check_tokenizer(Path(sys.argv[1])))
    print(json.dumps(m, indent=2))
