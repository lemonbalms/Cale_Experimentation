"""Isolate the six reads into the last token after a one-position intervention."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_sluice as prev
from experiments.cale.causal_stats import check

ROOT, ROWS, ORIGINS = prev.ROOT, prev.ROWS, prev.ORIGINS
SEED, DRAWS, FAMILY = 778732, 10000, 4096
LEVELS = tuple(range(34, 40))
ALL = 63
PAIRS = {"n": ("native", "second"), "f": ("first", "joint")}
# Bits 0..5 say which layers' final query sees a replaced prefix.
# The two masks select state 61 and its possible downstream relay at 62.
ROUTES = {f"m{k}": (k, k) for k in range(64)}
ROUTES.update(direct=(63, 0), relay=(0, 63))
for i in range(35, 40):
    b = 1 << (i - 34)
    for pos, pair in ((61, (b, 0)), (62, (0, b))):
        ROUTES[f"at{i}_{pos}"] = pair
        ROUTES[f"off{i}_{pos}"] = tuple(63 ^ v for v in pair)


def histories(i):
    """Every history is materialized once until it branches."""
    mask = (1 << (i - 33)) - 1
    return sorted({(x & mask, y & mask) for x, y in ROUTES.values()})


def label(bg, x, y):
    return f"{bg}.{x}.{y}"


ROUTED = tuple(f"{bg}.{k}" for bg in PAIRS for k in ROUTES)
# Transfer/reset the KV-derived single read, and the whole read for comparison.
CROSS = {
    "T": ("native", "joint", 12),
    "ST": ("second", "joint", 12),
    "Fu": ("first", "native", 12),
    "Ju": ("joint", "native", 12),
    "H": ("native", "joint", 31),
    "SH": ("second", "joint", 31),
    "Fh": ("first", "native", 0),
    "Jh": ("joint", "native", 0),
    "K": ("native", "joint", 4),
    "V": ("native", "joint", 8),
}
# H and SH copy the whole output, Fh and Jh reset it.
SUMS = {"sumST": ("second", "T"), "sumJ": ("Ju", "T"), "sumH": ("Jh", "H")}
WEIGHTS = ("bank0", "bank1", "rescue7", "rescue6")
PARAM = tuple(k + t for k in WEIGHTS for t in ("N", "J"))
ARMS = ("native", *ORIGINS, *ROUTED, *CROSS, *SUMS, *PARAM)
CALLS = tuple(
    len(ROWS)
    * (
        3
        + (0 if i < 34 else len(ORIGINS) + 2 * len(histories(i)))
        + (
            len(CROSS) + len(PARAM) + 4
            if i == 35
            else len(CROSS) + len(PARAM) + len(SUMS)
            if i > 35
            else 0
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
    "arms": ARMS,
    "calls": CALLS,
    "pairs": PAIRS,
    "routes": ROUTES,
    "cross": CROSS,
    "sums": SUMS,
    "732": "192 fresh disjoint stems in two 96 blocks. Original 726 eligibility and checks, retain all errors and ties. At 34 entrance obtain N, F=58, S=61, J=both from paired wording and control 59+60. Replay from N to S and independently F to J. Every layer 34..39 gives the last query an independently specified prefix at 61,62. Keep its own evolving state. Check the earlier prefix, all-native and all-edited paths exactly at every layer. No suffix scoring shortcuts.",
    "733": "For each pair b to d and metric, compute R=1-sum((x-d)^2)/sum((b-d)^2) on fixed margins. Each of 62 proper joint layer sets and each of 22 positional selections must exceed half, exceed its complementary route, and complement below half. Require both contexts, near and far, and both backgrounds. Report inclusion-minimal sets and intersection. Each position-specific single is tested against its own complement. A direct-vs-relay contrast compares all 61 to all 62, including layer 34 where 62 cannot yet change.",
    "734": "Report N-relative strict reciprocal switches and both winners relative to J. Separately use S vs N and J vs F for the route-specific questions. Require a reversal in both blocks and both contexts before claiming full reproduction, all those strict winners preserved, and no new reversals. Descriptive only. Do not equate score travel, reciprocal switches and correctness. For each singleton show all outcomes and perform independent recount.",
    "735": "At layer 35 exchange pre-norm K+V at 58 and keep only head 7 at 60 after gating. Recheck T above half H=full read and above K and V separately on wording travel I. Cross T with S and reset it inside F,J. For matching J from N require ST over half and above S and T, Ju below half, ST above Ju. Also compare S+T-N after 35 vs live ST. For Ju+T-N and Jh+H-N match J with both branches helpful, nonidentical and combined error below a tenth, each constituent and adding scores. Live suffix, fixed native runner as secondary.",
    "736": "Zero the actual layer 35 key and value projection rows of shared group 0 or 1, every token, on N and J. Restore from independent checkpoint and require exact output restoration. In disabled group 0 also restore the unablated single 60 output of head 7 or 6 inside its corresponding pass. Compare J-N under the same parameters to the fixed original target change. For bank specificity require J positive, bank0 below half J and below bank1. For isolated rescue require original deficit positive, recovery over half the deficit, better than 6, and closer in squared distance to original J-N than either control. Count changes in base accuracy. No permanent task storage claim.",
    "737": "One-sided exact nonzero sign tests of the prespecified positive contrasts on 192 paired stem sums with positive means in both separate 96 blocks and p<.025/4096. Both contexts and both fixed candidates required for all claims. Ten thousand paired resamples within blocks. Sparse decisions descriptive. Report all failures without adapting gates.",
}


@lru_cache(maxsize=1)
def stems():
    item = prev
    extra = []
    for _ in range(7):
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
            prev.prev.prev.prev.prev.prev.prev.prev.variants(s)[c]
            for s in stems()[96 * b : 96 * (b + 1)]
        ]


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
        parent == json.loads((ROOT / "pivot-sluice-inputs.json").read_bytes()), "prior"
    )
    return {
        "index": parent["index"],
        "previous": lab_plan.digest(parent),
        "plan": lab_plan.digest(PLAN),
        "pairs": lab_plan.digest(stems()),
    }


if __name__ == "__main__":
    body = json.dumps(spec(), indent=2)
    with (ROOT / "pivot-last-reads-inputs.json").open("x") as f:
        print(body, file=f)
