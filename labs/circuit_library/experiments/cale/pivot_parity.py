"""Independent causal test of the natural layout-by-question coefficient."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_concord as last
from experiments.cale import pivot_concord_coding as coding
from experiments.cale.causal_stats import check

ROOT, variants, position = last.ROOT, last.variants, last.position
FRAMES, LABELS, PANELS = last.FRAMES, last.LABELS, last.PANELS
CELLS, HEADS, READS = last.CELLS, last.HEADS, last.READS
DRAWS, FAMILY, SEED = last.DRAWS, last.FAMILY, 778682
indices = last.indices
SITES = last.SITES
GROUPS = {"seven": (7,), "six": (6,), "joint": HEADS}
EDIT = (
    "cut",
    "flip",
    "base",
    "add",
    "negative",
    "query",
    "layout",
    "cue",
    "order",
    "same",
    "borrow",
    "reverse",
    "readCut",
    "readFlip",
    "restFlip",
)
MATCH = ("matchQ", "matchL", "turn", "opposite")
NAMES = ("native", *(h + "." + e for h in GROUPS for e in (*EDIT, *MATCH)))
TESTS = (
    "remove",
    "write",
    "flip",
    "baseFlip",
    "cueDamage",
    "orderDamage",
    "cueRepair",
    "orderRepair",
    "aboveSame",
    *MATCH,
    "borrow",
    "reversal",
    "conservation",
    "readRemove",
    "readFlip",
    "readOverRest",
    "readHalf",
    "writeAboveHalf",
    "agreement",
)
FURTHER = ("jointOver7", "jointOver6", "excess", "lossOver7", "lossOver6", "lossExcess")
TAILS = 48 * len(READS) * (len(TESTS) * len(GROUPS) + len(FURTHER)) * 2
LIMIT = 0.05
PLAN = {
    "study": 682,
    "prior": lab_plan.digest(coding.PLAN),
    "groups": GROUPS,
    "arms": NAMES,
    "seed": SEED,
    "tests": TESTS,
    "joint": FURTHER,
    "family": FAMILY,
    "draws": DRAWS,
    "tails": TAILS,
    "limit": LIMIT,
    "682": "Disjoint 192 stems through 673, original two wordings. Same task, tokenizer and model. Confirm the 679 observation before any decision. In BX/XB and XY/YX, D in head 7 should recover both letters as unique extremes over A-Z. Test every stem in each block and wording, no training. Also give exact decoding rate for one natural state and equal-end contrast where D should not specify the correct response. For raw natural state use centered 26-way direct head read before later gains.",
    "683": "Question flip swaps q. Layout flip swaps z. Take M,Q,L,D in recipient orientation using all four actual post-gate vectors. Check reconstruction and exact donor corner permutations. Change only the final position after the gate in layer 35. Edit head 7, 6 or both and recompute both suffixes with exact unhook and BF16 restoration. D is computed from four forward states. It is not a stored self-contained answer.",
    "684": "Test native minus cut D, native minus reverse D, add D to M vs M, M+D vs M-D. Compare opposite-question and opposite-layout natural heads, both should hurt. Restoring D alone after either should help. Contrasting both opposite with either individually is a paired same-answer control in unequal panels. Require all tests through aboveSame and actual flip loss; additionally track per-item gains, losses and new errors under the two repairs. Stronger magnitude gate requires write vs M over half native vs cut.",
    "685": "At every recipient match unedited-to-flip displacement after BF16 o_proj to flipping Q, flipping L and both signs of an orthogonal block rotation (swap output halves, negate one). Require all four controls above flip, no unmatched distances outside 5 percent or zero controls. Cross-frame test: substitute the signed D from the other original wording at same stem, cue and layout into x-D. Expect positive repair over cut and above reversed donation. Report difference from native both directions, not an equivalence test. No claim of cross-list or cross-task transfer.",
    "686": "Block or reverse only the part of D in the head's own 25-dimensional uppercase space. Require positive removal and reversal costs, reversal worse than reversing only the complement and greater than half of full reversal cost. Four-corner causal pathway gate = 684 basic, matched, donor and readout tests together on both unequal panels. Require independently paired native wins and per-item sign agreement between direct signed D and removal cost for stronger read-to-use claim. Joint effects must beat both singles individually before considering joint predominance. Test nonadditive excess for both removal and reversal separately.",
    "687": "Use native target minus designated rival at full live output. MLP-fixed secondary. Same original eligibility and signed testing as 673 (both questions per layout, 80/96 and 17/24 and positive mean margin in all quarters, positive mean and net signs all quarters, exact sign p<.025/524288 per direction). Require 16/16 separately per unequal panel, BB/XX negative. Include all cells. Bootstrap 10000 times pairing all variants of each stem within blocks. Sign agreement above half, ties no credit. Report a full four-state eligibility audit separately.",
}


@lru_cache(maxsize=1)
def stems():
    return last.last.last.last.reserve(
        SEED,
        last.last.last.last.stems()
        + last.last.last.stems()
        + last.last.stems()
        + last.stems(),
    )


@lru_cache(maxsize=CELLS)
def words(i):
    block, c, _, _ = indices(i)
    return [variants(s)[c] for s in stems()[96 * block : 96 * (block + 1)]]


def rival(i):
    b, c, _, q = indices(i)
    return [
        [
            w[5 * (1 - q)] if c not in (1, 4) else ("B" if z else s[4])
            for z, w in enumerate(row)
        ]
        for row, s in zip(words(i), stems()[96 * b : 96 * (b + 1)], strict=True)
    ]


def encode(tok, job):
    last.last.lines.verify_tokens(tok)
    return last.last.last.last.encode(tok, job, cohort=words)


@lru_cache(maxsize=1)
def spec():
    v = last.spec()
    check(
        v == json.loads((ROOT / "pivot-concord-inputs.json").read_bytes())
        and TAILS <= FAMILY,
        "prior design",
    )
    return {
        "index": v["index"],
        "previous": lab_plan.digest(v),
        "plan": lab_plan.digest(PLAN),
        "block": 0,
        "pairs": lab_plan.digest(stems()),
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
