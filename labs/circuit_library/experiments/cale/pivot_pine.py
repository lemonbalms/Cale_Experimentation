"""Freeze a held-out-from-calibration, within-panel mechanism test of the AC coordinate."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_fir as old
from experiments.cale.causal_stats import check

ROOT, PRIOR, FRAMES, PANELS = old.ROOT, old.PRIOR, old.FRAMES, old.PANELS
NATIVE, FULL = old.NATIVE, old.FULL
SOURCES, ARMS = old.SOURCES, old.ARMS
FAMILY = 65536
SEED = 295907
pairs = old.pairs
DOSES = ("pulse", "natural")
CONTEXTS = ("insert", "restore")
BRANCHES = ("sum", "mlp", "both")
PARTS = ("axis", "write", "remainder")
SUBSETS = (
    "axis",
    "write",
    "axis_write",
    "remainder",
    "axis_remainder",
    "off_axis",
    "all",
)
MATRICES = ("gate_proj", "up_proj", "down_proj", "shared_expert_gate")
TARGETS = (("pulse", "C"), ("natural", "C"), ("natural", "A"))
SENSES = ("plus", "minus")


def variants(k):
    return (*SUBSETS, "constant") if k == "pulse" else SUBSETS


PLAN = {
    "index": 477,
    "seed": SEED,
    "family": FAMILY,
    "panels": PANELS,
    "sources": SOURCES,
    "frames": FRAMES,
    "targets": TARGETS,
    "parts": PARTS,
    "masks": SUBSETS,
    "directions": CONTEXTS,
    "branches": BRANCHES,
    "477": "Reuse the three panels of 473 for mechanistic narrowing only. Keep 979 fresh candidates untouched. No pooling. For each list pair measure the clean last-token residual supplied to layer 39, and its live counterpart after +36 on the historical AC axis at the 38 input bypass. Decompose the full difference into its rank-one projection along that fixed unit direction, the change of the actual MLP38 write orthogonal to it, and the remaining vector including rounding. Project the write before subtracting to prevent double-counting. Recombine all subsets. Separately add or subtract exactly 36 along the axis without fitting to the example.",
    "478": "Insert each subset into the clean residual holding 39 attention including its gain clean. Remove it from the changed residual with 39 attention held changed. Apply only to the final sum, only to the input to MLP39 (including gain and rerouting), or to both. Compare real unedited full-vocabulary correct margin and strict wins vs the corresponding starting point. A candidate must clear controls separately for insertion loss and restoration gain on the same branch across all four wordings and both leading panels. Retain failure transitions and ties. Compare native, damaged, and all-direct restoration to 473, separately from the statistical tests. No inference about minimal coordinates from comparisons of seven subsets.",
    "479": "Repeat with the actual other list's final state, replacing only its ending A or C. Decompose the true last-token residual difference and the true write change as for +36. Use the matched clean peer's whole attention and gain for removal, the receiver's native attention for insertion. Require the fully moved state with peer attention to match the peer's unedited logits. Test both directions on A and C, and first and last independently. Score always against the receiver's original target. Retain first-letter side effects and donor-letter wins as diagnostics.",
    "480": "Per intervention use two opposite orthogonal rotations of the realized movement at the layer input and two at the final hidden state. Rotate within streams in both places. Require length error and absolute cosine <=.05 for both controls pooled separately by worker and ending. The BF16 realized movement must be within .05 relative L2 of the intended vector per worker and ending. Preserve baseline eligibility on both endings, fixed axis identity, native versus rolled hidden equality and full undo. Two-sided inventory of one-sided sign tests on 96 paired stems, ignoring ties. Each tail p<.025/65536 and positive net in each fixed block of 24 against zero and each absolute control, 63360 comparisons. Report wins separately from margins, strict ties are errors. Intervals bootstrap 96 stems keeping four wordings together. Opportunity calculation before outcome interpretation. No new independent panel claims.",
}


@lru_cache(maxsize=1)
def spec():
    ref = old.spec()
    check(
        ref == json.loads((ROOT / "pivot-fir-inputs.json").read_bytes()),
        "prior input identity",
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
