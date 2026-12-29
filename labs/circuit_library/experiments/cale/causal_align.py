"""Causal test of option-value versus fixed-slot correspondence in the L23 relay."""

from experiments.cale import causal_conduit as design
from experiments.cale import preflight
from experiments.cale.causal_stats import check

NAME = "align-64"
SEED = 280107
weight = design.weight
project = design.project
BATCH = 10
MODES = ("flip", "stay")
ARMS = (
    *design.REFERENCE,
    "document",
    *(mode + "_" + kind for mode in MODES for kind in ("slot", "value", "ctrl")),
)
PLAN = {
    "rowspec": "48 fresh ordered lists of four distinct two-digit numbers, right first, both Korean endings. Full factorial of swapping the two endpoints among the printed options (flip) and exchanging the two interior numbers (stay), leaving the source list unchanged. For each layout keep both directions. A fifth auxiliary pair changes document number 1 to 2 only in the original layout. Use auxiliary L19 source line to test document perturbation, exclude auxiliary receivers. Check exact token layout. No training or correctness filter.",
    "cross": "For each of the four layouts use its flip partner and its stay partner. Compute only the donor difference induced by L19 list-line exchange at matched question style. Add to clean receiver on 24 choice tokens. Align the six-token blocks by the receiver's printed number (value) or keep their physical slot and letter fixed (slot). Align only deltas, never labels or complete donor states. Match to the corresponding same-layout shift norm across all choice coordinates per prompt after BF16. Per-mode cyclic control rotates value-aligned delta by 257 in the flattened channel axis, matched within 3%.",
    "primary": "Each ending and question direction separately. Average four layouts within list before 10000 paired within-panel resamples (recenter-45), positive means on both panels and positive lower CI. Reference requires 95% baseline gap and strict accuracy difference, source and relay effects above absolute rotation, positive loss on clamp, and exact reconstruction. For value or slot separately require positive flip transfer, beat other alignment on flip, flip advantage greater than absolute stay advantage (absolute per list after averaging reciprocal layouts), beat absolute document and matched flip control (absolute per prompt). Bonferroni 97.5% intervals across two alternative hypotheses. No equivalence inferred from non-significance. Also report correspondence contrast and interaction without specificity gates, strict hit counts and reciprocal endpoint reversals. No claim that number versus list role or letter versus absolute slot are distinguished.",
}
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "selection": weight.LOCK,
    "arms": list(ARMS),
    **PLAN,
    "site": "Post-L23 residual, then only the altered choice line propagates on an otherwise clean recipient. Document control replaces just post-L19 list, then passes just post-L23 choice line.",
}


def variant(r, layout):
    nums = r["list"]
    opts = list(r["options"])
    for flag, i, j in ((1, 0, 3), (2, 1, 2)):
        if layout & flag:
            a, b = opts.index(nums[i]), opts.index(nums[j])
            opts[a], opts[b] = opts[b], opts[a]
    slot = opts.index(r["matched"])
    q = r["question"]
    if layout == 4:
        check(q.startswith("문서 번호 1."), "wrong auxiliary")
        q = q.replace("문서 번호 1.", "문서 번호 2.", 1)
    return r | {
        "id": r["id"] + f"_{layout}",
        "layout": layout,
        "options": opts,
        "question": q,
        "mirror": opts.index(nums[0]),
        "gold": slot,
        "slot": slot,
        "letter": r["letters"][slot],
        "candidate": [a in nums[2:] for a in opts],
    }


def expand(data):
    return [
        variant(r, l)
        for i in range(0, len(data), 2)
        for l in range(5)
        for r in data[i : i + 2]
    ]


def rows():
    return expand(design.fresh(SEED, "align"))


def contract():
    return design.seal(rows(), RULES)
