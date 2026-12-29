"""322–323. Counterfactual assignment of two fixed donor letters to both endpoints."""

import hashlib
import json
import random
import sys
from contextlib import redirect_stdout
from pathlib import Path

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_foreign as prior
from experiments.cale.causal_stats import check

ROOT = prior.ROOT
GROUPS = ("322", "323")
SEEDS = (281537, 281551)
ORDERS = ("ends", "middle")
OPS = ("original.first", "original.last", "changed.first", "changed.last")
ARMS = (
    "clean",
    "alternative",
    *(a + "." + b for a in OPS for b in ("swap", "move", "rotate")),
    "undo.first",
    "undo.last",
)
I = {a: i for i, a in enumerate(ARMS)}
REPAIRS = ("undo.first", "undo.last")
LAYERS = prior.LAYERS
FAMILY = 2048
PAST = prior.PAST + [[w for pair in group for w in pair] for group in prior.panels()]


def change(w, order):
    check(order in ORDERS, "permutation")
    return "".join(w[i] for i in ((3, 1, 2, 0) if order == "ends" else (0, 2, 1, 3)))


def target(op, order):
    check(op in OPS and order in ORDERS, "donor")
    return int(op.endswith("last")) ^ int(order == "ends" and op.startswith("changed"))


def panels():
    pool = prior.order.available(PAST)
    out = []
    for seed in SEEDS:
        rng = random.Random(seed)
        rng.shuffle(pool)
        group = []
        for _ in range(96):
            a = pool.pop()
            ix = next(i for i, b in enumerate(pool) if set(a).isdisjoint(b))
            b = pool.pop(ix)
            group.append(["".join(rng.sample(w, 4)) for w in (a, b)])
        out.append(group)
    return out


PLAN = {
    "parent": lab_plan.digest(prior.PLAN),
    "report": "d8996085cb607ee670eb306e71b9256ed0b839cf9e9fd35ddc1ef3f69e35b436",
    "groups": GROUPS,
    "seeds": SEEDS,
    "pairs": panels(),
    "orders": ORDERS,
    "arms": ARMS,
    "layers": LAYERS,
    "question": "Does the -3 to -2 write transmit the selected letter rather than an invariant donor name or the mere presence of that letter? Confirm the English first recipient, last donor result of 320/321. Test reversal and the other directions separately.",
    "method": "Same English copy template in all rows. Hold both disjoint letter sets fixed. Cross first/last cue with original vs swapped endpoints on the donor only. Repeat swapping the middle two as a control. Preserve the recipient input. For each of the four possible donors inject only its -3 V as received at -2. Same matched move and rotation, independent checkpoint reloads after changed-first and changed-last, and lag-one removal check as 320. Natural layout until exit 31, then pack into 64 rows. Retain both layouts.",
    "tests": "For every order, donor condition, recipient role and instruction, test original loss and selected source letter gain against both natural baselines and stronger matched control per list. Also require gain for selected over unselected source endpoint and for this letter over its wins and margin under the other cue. In the endpoint intervention test this letter against the other order under the SAME cue. Each comparison uses both strict first wins and full-vocabulary competitor margin, four positive strata and adjusted one-sided lower bound at .025/2048 per independent cohort family with exact discrete and two 1.2M continuous draws. Include every pair.",
    "decision": "Require all natural gates for original and permuted words, matched geometry, exact replay and both reciprocal roles and cohorts. A cue transmits the selected symbol under endpoint reassignment only if both original and permuted conditions pass every test in ends and in middle. Claim two-way binding only if both source cues pass under the same recipient instruction. Do not infer equal strengths from success, interventional invariance from non-significance, or global storage. Also show descriptive same-item switches and controls.",
}


def inputs(tok):
    words = [w for groups in panels() for pair in groups for w in pair]
    unique = [v for w in words for v in (w, change(w, "ends"), change(w, "middle"))]
    x, m = prior.order.prepare(tok, unique, prior.order.CONDITIONS["copy"])
    check(len(x) == 1152 and m["length"] == 61 and m["cue"] == -20, "input schedule")
    return x, {"plan": lab_plan.digest(PLAN), "meta": m}


def frozen():
    path = ROOT / "pivot-foreign.json"
    check(
        hashlib.sha256(path.read_bytes()).hexdigest() == PLAN["report"],
        "prior measurements",
    )
    m = preflight.read(ROOT / "pivot-permute-inputs.json")
    check(m["plan"] == lab_plan.digest(PLAN), "permutation plan")
    return m


def metadata(job):
    check(job in range(3), "job")
    return {
        "job": job,
        "input": lab_plan.digest(frozen()),
        "plan": lab_plan.digest(PLAN),
        "pairs": [g[job::3] for g in panels()],
        "orders": list(ORDERS),
        "arms": list(ARMS),
    }


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        _, meta = inputs(preflight.check_tokenizer(Path(sys.argv[1])))
    print(json.dumps(meta, indent=2))
