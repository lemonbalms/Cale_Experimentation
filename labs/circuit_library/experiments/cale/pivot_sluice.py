"""Where does the layer 35 assistant-token signal come from? Frozen before replay."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_funnel as prev
from experiments.cale.causal_stats import check

ROOT, ROWS = prev.ROOT, prev.ROWS
SEED, DRAWS, FAMILY = 778726, 10000, 4096
ORIGINS = {"first": (58,), "second": (61,), "joint": (58, 61), "markers": (59, 60)}
# Bits for the raw operands of exactly one post-gate read.
BITS = {"Q60": 1, "G60": 2, "K58": 4, "V58": 8, "KV59_60": 16}
CUBE = tuple(f"mix{i}" for i in range(32))
# Additional cuts inside the unrestricted joint pass.
CUTS = (1, 2, 4, 8, 12, 16, 28, 3, 15)
CROSS = ("axis", "rest", "mean", "roll", "reverse")
MASKS = {
    "tip": ((60,), (7,)),
    "h6": ((60,), (6,)),
    "h15": ((60,), (15,)),
    "p59": ((59,), (7,)),
    "p62": ((62,), (7,)),
    "pair": ((60,), (6, 7)),
    "bank": ((59, 60, 62), tuple(range(8))),
    "full": (tuple(range(58, 64)), tuple(range(16))),
}
WEIGHTS = tuple(f"{kind}{h}" for kind in ("Q", "G") for h in (7, 6, 15))
ARMS = (
    "native",
    *ORIGINS,
    *CUBE,
    *(f"stop{i}" for i in CUTS),
    *CROSS,
    *(k + s for k in MASKS for s in ("", "Off", "Sum")),
    *(k + s for k in WEIGHTS for s in ("N", "J")),
)
# 35 includes a native/joint calibration pass, all branches except sums, and
# an actual reinserted target inside the joint pass. All layers also rerun N.
CALLS = tuple(
    len(ROWS)
    * (
        3
        + (
            0
            if i < 34
            else len(ORIGINS)
            if i == 34
            else len(ARMS) - 1 + (3 - len(MASKS) if i == 35 else 0)
        )
    )
    for i in range(40)
)
PLAN = {
    "prior": lab_plan.digest(prev.PLAN),
    "rows": ROWS,
    "sites": ORIGINS,
    "seed": SEED,
    "draws": DRAWS,
    "family": FAMILY,
    "masks": MASKS,
    "bits": BITS,
    "arms": ARMS,
    "calls": CALLS,
    "726": "192 fresh disjoint sets, same 720 two contexts and two wordings, both questions, placements, unequal panels. No filtering. 34 entrance swap both newlines J or each. Check actual 35 pre-output head 7 at assistant 60 equals J on 58-only and N on 61-only. Require J changes that head. Neighbor markers separate. Restore every input, every head swap and native layer. Original eligibility as 720.",
    "727": "For score travel I (720) test T=tip at 60 vs bank: positive bank, T above half bank, h6, h15, p59, p62. Require positive J, T above half J and tipOff below for dominant read. Other 35 heads stay live. For each of 30 nonempty proper raw factor subsets in the isolated T-only path require positive T, transfer over half T, complement below, transfer over complement. Independently use same contrasts for recovery of the 256-vector using squared distance to the true T. Require both tests for a path. No uniqueness claim. For specified stop subsets additionally test whether restoring only those inputs inside J leaves less than half J.",
    "728": "Use the change from N to J at 35.7 token 60. For each row estimate a fixed direction from 32 different stems, both placements, opposite block, other context, other panel and opposite question, same wording and job. Transfer its projection, complement, mean vector alone, 31-channel rotation scaled to the norm of the projection and negative projection. Report cosine, squared projected fraction, outcomes and I. Require both blocks separately above half T for projection and mean, below half T for complement, above rotation and negative projection. Descriptive, no independent-stem inference with shared donors.",
    "729": "At layer 35 split J into each isolated slice and J with it reset. Add the two states minus N in FP64 cast once before 36, rerun to vocabulary. For each split squared error relative to J must beat both single paths and be below one tenth original J movement, and separately beat adding output scores. Compare tip vs full and trivial split controls. Also require each path alone improves on N and both disrupt J for nontrivial reconstruction. Count reciprocal decisions, new switches, top-1, all ties, exact IDs and both directions on identical pairs. Replicate 720 full split if every source reversal in both blocks of both contexts has identical winners with no ties. Sparse outcomes descriptive.",
    "730": "Remove Q or gate rows (256 rows each) of head 7, 6 or 15 at layer 35 for every token. Use independent checkpoint slice to restore and rerun each attention. Require positive transfer in the native-weight reference; compare reduction under each head-7 ablation to both matched controls on J-N using fixed original d and also require above half reduction. Separately test loss of original target lead vs both controls. Report gains, losses and ties in all arms. Do not infer task specificity from broad impairment.",
    "731": "Paired stem sums, exact one-sided nonzero sign p<.025/4096 and positive means separately in 2 blocks of 96. For score claims require all four fixed contrasts (both contexts and near/far). For head distances require both contexts. 10000 resamples inside blocks. Frozen original rival secondary. Projected controls descriptive. Results on same examples may not redefine gates.",
}


@lru_cache(maxsize=1)
def stems():
    item = prev
    extra = []
    for _ in range(6):
        extra.extend(item.stems())
        item = item.prev
    extra.extend(item.stems())
    ref = item.previous
    old = ref.previous
    for _ in range(5):
        extra.extend(old.stems())
        old = old.last
    exclude = {
        frozenset(w) for s in ref.stems() for row in ref.pairs.layouts(s) for w in row
    }
    exclude.update(frozenset(w) for s in extra for row in item.variants(s) for w in row)

    def fresh(s):
        a = item.variants(s)
        return () if any(frozenset(w) in exclude for row in a for w in row) else a

    return ref.reserve.reserve(SEED, extra, layouts=fresh)


class Panel(prev.Panel):
    def words(self, i):
        b, c, _, _ = self.indices(i)
        return [
            prev.prev.prev.prev.prev.prev.prev.variants(s)[c]
            for s in stems()[96 * b : 96 * (b + 1)]
        ]


def donor(i):
    # In the compact order, bit 1 is the wording, all other bits change.
    return i ^ 29


def encode(tok, job):
    a = [Panel(k).encode(tok, job) for k in (0, 1)]
    seq = [a[k][n] for k, n in ROWS]
    check(
        len({tuple(t[58:]) for row in seq for t in row}) == 1
        and tok.decode([seq[0][0][60]]) == "assistant",
        "assistant",
    )
    return seq


@lru_cache(maxsize=1)
def spec():
    parent = prev.spec()
    check(
        parent == json.loads((ROOT / "pivot-funnel-inputs.json").read_bytes()), "prior"
    )
    return {
        "index": parent["index"],
        "previous": lab_plan.digest(parent),
        "plan": lab_plan.digest(PLAN),
        "pairs": lab_plan.digest(stems()),
    }


if __name__ == "__main__":
    body = json.dumps(spec(), indent=2)
    with (ROOT / "pivot-sluice-inputs.json").open("x") as f:
        print(body, file=f)
