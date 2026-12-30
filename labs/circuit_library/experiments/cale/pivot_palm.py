"""Freeze the 39 MLP factorization and the output-weight intervention."""

import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_yew as old
from experiments.cale.causal_stats import check

ROOT, PRIOR, FRAMES = old.ROOT, old.PRIOR, old.FRAMES
NATIVE, FULL, ARMS = old.NATIVE, old.FULL, old.ARMS
PANELS = ("screen", "new1", "new2")
SEED = 297209
FAMILY = 32768
BANKS = ("shared", "routed", "eight", "others", "all")
EDITS = ("cut", "plus", "minus")
MASKS = {
    "content": 1,
    "routing": 2,
    "shared": 4,
    "gate": 8,
    "gain": 16,
    "routed": 3,
    "common": 12,
    "full": 31,
}
PATHS = {
    f"{kind}.{k}": (0, m) if kind == "open" else (31 ^ m, 31)
    for kind in ("open", "block")
    for k, m in MASKS.items()
    if k != "full" or kind == "open"
}
DIRECT = ("held", "moved")
METRICS = ("pair", "margin", "win")
PLAN = {
    "index": 485,
    "seed": SEED,
    "panels": PANELS,
    "frames": FRAMES,
    "family": FAMILY,
    "masks": MASKS,
    "paths": PATHS,
    "banks": BANKS,
    "edits": EDITS,
    "metrics": METRICS,
    "direct": DIRECT,
    "485": "Use only the first 96 stems of 481 for ranking. Replay the measured AC-coordinate insertion with attention fixed. On last questions, sum the signed change of each selected expert's weighted output projected on unit head[A]-head[C], positive for C host and negative for A. Sum both orientations, four wordings and all three workers. Freeze the eight largest signed totals, ties by ascending id, before processing any held-out readouts. Confirmation uses previously unused pairs 288:480 of the 476 draw, in two separate panels.",
    "486": "For each original host and projected peer states at 39, cross five MLP factors: feature input to routed experts, selected ids with weights, shared expert output, shared sigmoid gate, four-stream MLP gain. Read all 32 combinations with host and moved direct input held separately. Require exact reconstruction, undo, order permutation, native peer and all four old endpoints. Attribute the full change by averaging over 120 orders. Test each open and block contrast versus zero and two opposite 90-degree rotations of its actual hidden change. For blocking assess the change from blocked to full. Require both signed contrasts to agree for a component claim.",
    "487": "At the final position only, project the layer 39 BF16 down matrices away from the unit A-C decoder contrast. Use detached weight copies with the original projection kernels. Compare to adding or subtracting the perpendicular, pairwise 90-degree rotation of the removed component. Cross shared alone, all routed, the frozen eight, other routed, both banks. The complement of eight restores them after blocking routed experts. Recompute unedited after edits and require equality. Require relative length error and absolute cosine <=.05 for rotation controls and remaining projected weight norm <=.05 of original. Preserve the native, donor, matrix and prompt checks. No other weights change.",
    "488": "Score each target from the opposite endpoint for transfers. For first questions score the unchanged first token, also record oriented target A-C score separately. Compare unedited minus edited for transfer change (moved MLP minus host MLP with direct input fixed) and moved endpoint level, against zero and both absolute parameter controls. Separately compare unperturbed original host behavior against each weight edit, scoring its own target. Strict wins require a positive margin over every other token. Require standard baseline eligibility, transfer error <=.05 per worker and ending, and absolute cosine and length error <=.05 for hidden rotations. No screen votes. 16 held-out frames x 2 targets x 3 metrics x 2 signs x 3 comparisons x (2 direct backgrounds x (15 paths + 2 x 5 banks) + 5 native edits) = 31680 tails. Each sign p<.025/32768 ignoring ties, positive balance in all four blocks of 24, all four wordings and both panels separately. Report first questions as scope checks. Intervals resample 96 lists with their four wordings intact, 10000 times.",
}


def select(totals):
    check(len(totals) == 256, "expert count")
    return sorted(range(256), key=lambda j: (-totals[j], j))[:8]


@lru_cache(maxsize=1)
def pairs():
    candidates = list(old.capacity.candidates())
    rng = random.Random(SEED)
    return old.pairs()[:96] + [rng.sample(x, 2) for x in candidates[288:480]]


@lru_cache(maxsize=1)
def spec():
    ref = old.spec()
    check(
        ref == json.loads((ROOT / "pivot-yew-inputs.json").read_bytes()),
        "previous inputs",
    )
    return {
        "index": ref["index"],
        "block": 0,
        "previous": lab_plan.digest(ref),
        "pairs": lab_plan.digest(pairs()),
        "plan": lab_plan.digest(PLAN),
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
