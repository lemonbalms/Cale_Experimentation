"""Preregister a portable endpoint contrast and a factorial cancellation test."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_estuary as pairs
from experiments.cale import pivot_parity as previous
from experiments.cale import pivot_strait as reserve
from experiments.cale.causal_stats import check

ROOT, SEED, DRAWS, FAMILY = previous.ROOT, 778688, previous.DRAWS, previous.FAMILY
CELLS, HOLDOUT = pairs.CELLS, pairs.HOLDOUT
indices, donor, position = pairs.indices, pairs.donor, pairs.position
LABELS, HEADS, READS, PANELS = pairs.LABELS, pairs.HEADS, pairs.READS, previous.PANELS
SITES = previous.SITES
FACTORS = ("M", "Q", "L", "D")
MASKS = ("native", *(f"drop{k}" for k in range(1, 16)))
SOURCES = ("same", "cross", "novel", "query", "order")
PAIRS = tuple(x + sign for x in SOURCES for sign in ("P", "N"))
MATCH = ("homeQ", "homeL", *("size_" + k for k in PAIRS))
NAMES = (*MASKS, "weight", "cut", "flip", "flipQ", "flipL", *PAIRS, *MATCH)
AUX = ("native", "cut", "flip", *PAIRS, *MATCH)
TESTS = (
    "remove",
    "reverse",
    "homeQ",
    "homeL",
    "sameAdd",
    "sameLoss",
    "sameSign",
    "crossAdd",
    "crossLoss",
    "crossSign",
    "sizeSameAdd",
    "sizeSameLoss",
    "sizeCrossAdd",
    "sizeCrossLoss",
    "beyondQuery",
    "beyondOrder",
    "beyondNovel",
    "beyondAll",
    "crossBeyondAll",
    "novelAdd",
    "novelLoss",
    "novelSign",
    "novelOverSame",
    "novelMatched",
    "novelBeyond",
    "specificity",
    "onlyD",
    "full",
    "smaller",
    "push",
    "offset",
    "halfOffset",
    "phiM",
    "phiQ",
    "phiL",
    "phiD",
    "offsetM",
    "offsetQ",
    "offsetL",
    "weight",
    "weightDiff",
    "nonlinear",
    "readHalf",
    "carryHalf",
)
TAILS = 2 * HOLDOUT * 2 * len(READS) * len(TESTS)
LIMIT = 0.05
PLAN = {
    "study": 688,
    "prior": lab_plan.digest(previous.PLAN),
    "seed": SEED,
    "names": NAMES,
    "factors": FACTORS,
    "aux": AUX,
    "tests": TESTS,
    "family": FAMILY,
    "draws": DRAWS,
    "tails": TAILS,
    "limit": LIMIT,
    "688": "192 unseen bundles of 12 distinct letters E-Z. Blocks 96 each. No shared unordered letter sets across bundles or with discovery, through 682. Use the 643 four donor panels, both original wordings, questions and placements. Receiver panels BX/XB and XY/YX both required, BB/XX descriptive. Read every donor natively. Gate home effects on all four receiver corners and transport also on all four donor corners actually used, including alternate wording for the same endpoints and novel UV endpoints in this wording.",
    "689": "Gated layer 35 head 7 on final token only. Resolve M,Q,L,D in recipient orientation. Verify four-way reconstruction. At cut=x-D insert D from a new middle with unchanged or reversed endpoints. Also change both wording and middle. Compare a novel pair on the same new middle. Require both signs around cut, positive minus negative, plus-minus span beyond both absolute Q,L and novel spans matched armwise to home displacements at BF16 projection. Use half spans. Require original removal, reversal, both native flip controls, and all these tests for portable same-end path. Require additionally cross-wording signs and matched superiority for wording transfer. Track when same donor adds over half the home loss.",
    "690": "On receiver prompts also score the ordered donor's two novel letters as target and rival. Require UV insertion and removal signs around cut, positive half span, above abs same-end half span, and size-matched positive half span beyond absolute matched Q,L and same-end half spans. Specificity requires both matched own-over-other half span differences positive per item. Test combined by their minimum. Transfer of score preferences is distinct from a top token switch.",
    "691": "Compare the same D flip from native to length-matched Q and L flips, and donor positive versus negative pairs from cut matched separately to native and full reversal. Every BF16 output displacement in a comparison must have a nonzero reference and be within 5 percent. No rescaling of raw arms. Compute final vocabulary after live layer 35 MLP (primary) and fixed write, with 36-39 always live. Verify unhook and permutations.",
    "692": "Remove uppercase projections of all 16 subsets of M Q L D before o_proj. For gap costs relative to native, compute per-item Shapley values over the four parts. D alone and its Shapley value should be positive. Require full cost below D alone and the signed sum of the other three values below minus half phiD to claim majority offset. Test each negative value separately. Also measure D removal after the other three, full cost vs isolated costs, full cost against BF16 operator edit, D projection cost over half of unrestricted D loss. No assumption of exact BF16 equivalence.",
    "693": "Count transitions separately at native gap to runner-up <=1 vs >1 and recorded runner equal vs unequal to the opposite endpoint. Track which losses are ties, runner wins, opposite wins, other wins, new gains and same-item return after graft, including new errors. No inference from sparse transitions. Every primary effect needs 16/16 cells per unequal panel separately with the 682 rules, no exclusions. Both directions p<.025/524288 with all four quarters net positive and mean positive. Require original 80/96 and each quarter 17/24 strict wins and positive mean margin. Resample bundles 10000 times inside each block, preserving every repeated measure.",
}


def row_names(i):
    return NAMES if i < HOLDOUT else ("native",)


@lru_cache(maxsize=1)
def stems():
    past = []
    study = previous
    for _ in range(5):
        past.extend(study.stems())
        study = study.last
    return reserve.reserve(SEED, past, width=12, layouts=pairs.layouts, expected=9)


@lru_cache(maxsize=CELLS)
def words(i):
    b, c, _, _ = indices(i)
    return [pairs.layouts(s)[c] for s in stems()[96 * b : 96 * (b + 1)]]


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
    previous.last.last.lines.verify_tokens(tok)
    return reserve.encode(tok, job, cohort=words, cells=CELLS, indexer=indices)


@lru_cache(maxsize=1)
def spec():
    v = previous.spec()
    check(
        v == json.loads((ROOT / "pivot-parity-inputs.json").read_bytes())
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
