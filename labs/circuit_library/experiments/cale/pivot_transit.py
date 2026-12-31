"""Two consecutive cuts on fresh inputs, downstream of a reciprocal swap."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_neighbor as prev
from experiments.cale.causal_stats import check

SEED, DRAWS, FAMILY = 778710, 10000, 4096
ROOT = prev.ROOT
ROWS = tuple((j, n) for j in range(2) for n in range(24) if (n // 4) % 3 != 1)
CELLS = len(ROWS)
BANKS = {
    "early0": "heads.bank0",
    "early1": "heads.bank1",
    "final0": "final.bank0",
    "all0": "heads.bank0",
}
ARMS = (
    "native",
    "late",
    "markers",
    *(k + "." + z for k in BANKS for z in ("only", "closed")),
    *(
        f"{k}.{i}.{z}"
        for k in ("late", *BANKS)
        for i in (37, 38)
        for z in ("only", "closed")
    ),
)
TESTS = (
    "source",
    "only",
    "block",
    "onlyMore",
    "read",
    "readBlock",
    "send",
    "interrupt",
    "sendMore",
    "over37",
    "overOther",
    "overFinal",
    "overEarlier",
    "overFull",
    "overMarker",
)
PLAN = {
    "previous": lab_plan.digest(prev.PLAN),
    "seed": SEED,
    "draws": DRAWS,
    "family": FAMILY,
    "rows": ROWS,
    "arms": ARMS,
    "tests": TESTS,
    "banks": BANKS,
    "frames": prev.prev.prev.FRAMES,
    "710": "192 fresh stems, two blocks of 96, both 706 contexts with identical token layout. Retain both unequal-end panels and all original errors. Repeat both directions at 34. Compare 58+61 to 59+60. At 35, isolate heads 0-7 at positions 58:63 (excluding position 63) in the input to the output projection. Restore that same component from native into the exchange. Repeat with heads 8-15, final-position heads 0-7, and heads 0-7 at all positions. Require the pre-58 states to match. Check permutation, BF16, hook removal and exact re-insertion.",
    "711": "From the 35-only branch send only the final residual after 38 into native and separately reset that residual to native in the branch, leaving everything else from the branch. Repeat after 37, in the other three banks, and directly on the unrestricted joint swap. All suffixes recomputed including 39. Recheck endpoint and true rank accounting. Test both fixed inward and far margins for the two backgrounds separately. Eligibility as 706 for each original row and placement. Examine all paired reversals, gains, losses, ties, same original rivals and reciprocal decision retention descriptively. No decision claim from sparse pairs.",
    "712": "Use I from 706 (d^2-(u-d)^2, signed stem sum with one shared pooled denominator). L joint, A early0.only, B early0.38.only, C early0.38.closed. Positive tests in order: L, A-L/2, L/2-early0.closed, A-early0.closed, late.38.only-L/2, L/2-late.38.closed, B-A/2, A/2-C, B-C, B-early0.37.only, B-early1.38.only, B-final0.38.only, A-final0.only, B-L/2, L-markers. First 13 required for serial mediation of the isolated signal, all 15 for dominance over half of the total with position specificity. Both block means positive, one-sided nonzero sign p<.025/4096 per contrast over 192 stem sums, all conditions required across both contexts and both metrics. Report each failure separately. 10000 paired draws within block. No permanent storage claim.",
}


@lru_cache(maxsize=1)
def stems():
    earlier = prev.prev.prev.prev
    ref = earlier.previous
    old = ref.previous
    extra = [
        *prev.stems(),
        *prev.prev.stems(),
        *prev.prev.prev.stems(),
        *earlier.stems(),
    ]
    for _ in range(5):
        extra.extend(old.stems())
        old = old.last
    exclude = {
        frozenset(w) for s in ref.stems() for row in ref.pairs.layouts(s) for w in row
    }

    def fresh(s):
        a = earlier.variants(s)
        return () if any(frozenset(w) in exclude for row in a for w in row) else a

    return ref.reserve.reserve(SEED, extra, layouts=fresh)


class Panel(prev.Shard):
    def words(self, i):
        b, c, _, _ = self.indices(i)
        return [
            prev.prev.prev.prev.variants(s)[c] for s in stems()[96 * b : 96 * (b + 1)]
        ]


def encode(tok, job):
    a = [Panel(k).encode(tok, job) for k in (0, 1)]
    return [a[k][n] for k, n in ROWS]


@lru_cache(maxsize=1)
def spec():
    before = [prev.Shard(k).spec() for k in range(2)]
    check(
        all(
            x == json.loads((ROOT / prev.Shard(k).inputs).read_bytes())
            for k, x in enumerate(before)
        ),
        "sealed inputs",
    )
    return {
        "index": before[0]["index"],
        "previous": lab_plan.digest(before),
        "plan": lab_plan.digest(PLAN),
        "pairs": lab_plan.digest(stems()),
    }


if __name__ == "__main__":
    with (ROOT / "pivot-transit-inputs.json").open("x") as f:
        print(json.dumps(spec(), indent=2), file=f)
