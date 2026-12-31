"""Independent head-position crosses, matched writes and a held-out replay."""

import json
from functools import lru_cache
from itertools import combinations

from experiments.cale import lab_plan
from experiments.cale import pivot_crossroads as prev
from experiments.cale.causal_stats import check

ROOT, SEED, DRAWS, FAMILY = prev.ROOT, 778720, 10000, 4096
SITES, ROWS = prev.SITES, prev.ROWS
# Replay every second-background last-letter row. Keep these outside fresh inference.
REPEAT = tuple(i for i, (ctx, n) in enumerate(ROWS) if ctx and n % 2)
CELLS = len(ROWS) + len(REPEAT)
SPOTS = (59, 60, 62)
SETS = {
    "".join(str(SPOTS.index(i) + 1) for i in group): group
    for n in (1, 2, 3)
    for group in combinations(SPOTS, n)
}
PAIR = {"p": (6, 7), "c": (14, 15)}
SINGLES = {"a": (6,), "b": (7,), "u": (14,), "v": (15,)}
MASKS = {
    **{k: prev.MASKS[k] for k in ("all", "rest", "restCtrl", "early")},
    "residue": (SPOTS, tuple(range(6))),
    **{
        k + t: (loc, h)
        for t, loc in SETS.items()
        for k, h in {**PAIR, **SINGLES}.items()
        if len(t) != 2 or k in PAIR
    },
}
FOLLOW = ("source", "all", "allOff")
WRITES = ("Att", "Mlp")
LEVELS = (37, 38, 39)


def arms_at(i, repeat=False):
    if i < 34:
        return ()
    arms = ["source"]
    if i >= 35:
        arms.extend(("all", "allOff") if repeat else (*MASKS, "allOff", "pOff"))
    for j in range(35, i + 1):
        arms.append(f"sum{j}")
        if j in LEVELS:
            arms.extend(f"{j}{k}{v}" for k in WRITES for v in ("Only", "Stop", "Sum"))
            arms.append(f"{j}Mid")
        if j == 38 and not repeat:
            arms.extend(("pairOnly", "pairStop", "pairRead", "pairBlock"))
    return tuple(arms)


def order(repeat=False):
    return (
        "native",
        *(
            s + "." + k
            for s in (("late",) if repeat else SITES)
            for k in (*arms_at(39, repeat), "sumMix")
        ),
    )


ARMS = order()
OLD = order(True)


def calls(i, repeat):
    # Postlayer sums and last-state exchanges do not require another layer call.
    n = len(arms_at(i, repeat)) - int(i >= 35) - 2 * int(i == 38 and not repeat)
    return 3 + n * (1 if repeat else 2)


CALLS = tuple(
    len(ROWS) * calls(i, False) + len(REPEAT) * calls(i, True) for i in range(40)
)
PLAN = {
    "prior": lab_plan.digest(prev.PLAN),
    "rows": ROWS,
    "repeat": REPEAT,
    "arms": ARMS,
    "old": OLD,
    "masks": MASKS,
    "sites": SITES,
    "calls": CALLS,
    "seed": SEED,
    "family": FAMILY,
    "draws": DRAWS,
    "720": "192 fresh six-letter sets, 2 separate 96-set blocks, both wordings, backgrounds, placements, cues, unequal panels. Keep all native errors and ties. Source L = swap 58+61 at layer 34 entrance. Also test 59+60 independently. Same original eligibility as 713. Re-run every second-context last-letter unequal row of 713 as an excluded historical check. Require unchanged tokens, native vocabulary hash, full strict ranks and margins for matched branches. Do not pool.",
    "721": "At 35 use pre-output head slices. R = heads 0-7 on 59,60,62. P = heads 6+7 on those positions. For any positional subset of P require R>0, effect above half R, above complementary positions of P (zero if empty), and above heads 14+15 on same subset. For full P also require R/2 above R without 6,7. For individual heads (6 vs 14 or 7 vs 15 on each position or all three) require positive R, above its half, the other head and control. For closure in L require positive L, P > L/2 and POff < L/2. No uniqueness if multiple subsets pass.",
    "722": "At token 63 in layers 37,38,39 inject only the raw attention or MLP output from L into native, or reset it in L. Keep residual and gains live. Compare by the same fixed near and far gaps. For each cut require positive L, only above and reset below half L, only above reset. For selective 38 attention require that gate and only larger and reset smaller than all 5 matched alternatives. For serial P through 38 attention require the P closure gate, 38-only from P over half P, reset under and only above reset. Also exchange post-38 last state in P.",
    "723": "Measure strict reciprocal switches in pairs with exactly one single winner originally. For each origin, require at least one source switch in both blocks of each background, no shared source switch with attention clamped at 38 and all shared with MLP clamped at 38 to replicate the descriptive 713 pattern. Count actual exact token swaps and one-sided changes. Report overlap of only and elimination on reset. For a decision mediation claim also require >half of source reversals jointly maintained and removed, excess over every other matched cut, using sign tests by independent stem in both contexts. Report all ties and gains/losses. Do not infer necessity from this small count.",
    "724": "H all 16 layer-35 head outputs transferred alone from L. D keep L with these outputs reset. At each layer boundary 35 to 39 set changed suffix to H+D-N from that boundary cast once to original dtype, rerun all remaining layers. Also substitute summed states at the MLP entrance 37-39 and the final mixed representation and separately substitute the summed final raw write into L for each component. Compare with arithmetic on output scores. Test whether replacing a boundary by the sum hurts matching L more after 38 than after 37 and more after 39 than after 38, both directions separately. Use squared error relative to L, not the donor, all rows.",
    "725": "Strict exact swaps only for sparse signed trajectory versus same wrong token. Separate true BF16 1st place from a two-token sign and final dot product recomputed in FP64 on selected BF16 mixed states/weights. Revisit both old arithmetic ties and the changed wrong token. Do not infer causal onset just from a decoded margin. For comparisons over all rows use 713 I and the same 0.025/4096 one-sided nonzero exact sign threshold over 192 stem totals, both block means positive, all contexts and both fixed candidates required by origin. Paired bootstrap within blocks, 10000 draws. No claim from historical rows or a selected case.",
}


@lru_cache(maxsize=1)
def stems():
    base = prev.prev.prev.prev.prev.prev
    ref = base.previous
    old = ref.previous
    extra = [
        *prev.stems(),
        *prev.prev.stems(),
        *prev.prev.prev.stems(),
        *prev.prev.prev.prev.stems(),
        *prev.prev.prev.prev.prev.stems(),
        *base.stems(),
    ]
    for _ in range(5):
        extra.extend(old.stems())
        old = old.last
    exclude = {
        frozenset(w) for s in ref.stems() for row in ref.pairs.layouts(s) for w in row
    }
    exclude.update(frozenset(w) for s in extra for row in base.variants(s) for w in row)

    def fresh(s):
        a = base.variants(s)
        return () if any(frozenset(w) in exclude for row in a for w in row) else a

    return ref.reserve.reserve(SEED, extra, layouts=fresh)


class Panel(prev.Panel):
    def words(self, i):
        b, c, _, _ = self.indices(i)
        return [
            prev.prev.prev.prev.prev.prev.variants(s)[c]
            for s in stems()[96 * b : 96 * (b + 1)]
        ]


def encode(tok, job):
    a = [Panel(k).encode(tok, job) for k in (0, 1)]
    old = prev.encode(tok, job)
    return [a[k][n] for k, n in ROWS] + [old[i] for i in REPEAT]


@lru_cache(maxsize=1)
def spec():
    parent = prev.spec()
    check(
        parent == json.loads((ROOT / "pivot-crossroads-inputs.json").read_bytes()),
        "prior",
    )
    return {
        "index": parent["index"],
        "previous": lab_plan.digest(parent),
        "plan": lab_plan.digest(PLAN),
        "pairs": lab_plan.digest(stems()),
    }


if __name__ == "__main__":
    with (ROOT / "pivot-funnel-inputs.json").open("x") as f:
        print(json.dumps(spec(), indent=2), file=f)
