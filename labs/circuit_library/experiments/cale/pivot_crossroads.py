"""Matched source swaps, head output complements, late writes and parameter tests."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_transit as prev
from experiments.cale.causal_stats import check

ROOT, ROWS, CELLS = prev.ROOT, prev.ROWS, prev.CELLS
SEED, DRAWS, FAMILY = 778713, 10000, 4096
SITES = {k: prev.prev.SITES[k] for k in ("late", "markers")}
PREFINAL = tuple(range(58, 63))
BANKS = (tuple(range(8)), tuple(range(8, 16)))
MASKS = {
    "early": (PREFINAL, BANKS[0]),
    "other": (PREFINAL, BANKS[1]),
    "final": ((63,), BANKS[0]),
    "line": ((58, 61), BANKS[0]),
    "rest": ((59, 60, 62), BANKS[0]),
    "lineCtrl": ((58, 61), BANKS[1]),
    "restCtrl": ((59, 60, 62), BANKS[1]),
    "all": (tuple(range(58, 64)), tuple(range(16))),
    **{
        f"omit{h}": (PREFINAL, tuple(i for i in bank if i != h))
        for bank in BANKS
        for h in bank
    },
}
BOTH = ("early", "all")
PARAM = (7, 6, 15)
MID = ("source", *MASKS, *(k + "Off" for k in BOTH))
SERIAL = ("source", "early", "other", "final", "all", "allOff")
WRITES = ("source", "early", "allOff")
LATE = (
    *MID,
    *(k + "37" for k in ("early",)),
    *(k + side for k in SERIAL for side in ("38", "Stop")),
    *(k + side for k in WRITES for side in ("Att", "Mlp")),
)


def names(keys):
    return tuple(f"{s}.{k}" for s in SITES for k in keys)


ARMS = ("native", *names(LATE), *(f"weight{h}" for h in PARAM))
# Each ordinary row also has native, permuted, and a native rerun.
CALLS = {
    34: 5,
    35: 3 + len(names(MID)) + 2 * len(PARAM),
    36: 3 + len(names(MID)) + len(PARAM),
    37: 3 + len(names(MID)) + len(PARAM),
    38: 3 + len(names((*MID, "early37"))) + len(PARAM) + 4 * len(WRITES),
    39: len(ARMS) + 2,
}
PLAN = {
    "previous": lab_plan.digest(prev.PLAN),
    "seed": SEED,
    "arms": ARMS,
    "calls": CALLS,
    "draws": DRAWS,
    "family": FAMILY,
    "rows": ROWS,
    "sites": SITES,
    "masks": MASKS,
    "params": PARAM,
    "713": "192 fresh disjoint sets, 2 blocks, 2 backgrounds, both unequal panels and all errors as 710. Compare source L (58+61) and M (59+60) at input 34. Score next token only. Same eligibility per context. Each contrast on sums per stem needs BOTH block means positive and one-sided nonzero exact sign p<0.025/4096, across both contexts and near and far separately. Paired stratified bootstrap by stem, 10000 draws. No sparse decision claims. Freeze strongest original non-target for each recipient before edits, report against that same ID in both wordings, separately from changing top two, ties and fixed candidates.",
    "714": "For EACH origin independently repeat first 14 tests of 710, early=0:8 prefinal A, other=8:16, final=0:8 at 63. Report first 13 as serial gate, 14th as extra half, compare L-M separately. Reject unique origin unless beats M on all four. Test if A is concentrated at 58+61 (line) vs 59+60+62 (rest). Each subset must exceed half A, other subset and same-position matched heads. Head h in A influential if A minus omit h positive and above loss from omitting h+8 in other. Reinsert h for exact replay of full bank. No unique role from single knockouts.",
    "715": "Separate all layer 35 pre-o_proj outputs (all) from remaining path through layer 35 (allOff). Each needs >half source and opposite <half and greater than opposite with positive source. Count original reciprocal reversals maintained on each and suppressed by the opposite. For each source, A and allOff, compare last state after 38 only vs clamped as in 710. Separately clamp just the attention or MLP raw last output at 38 to native and recompute remaining operations. Claim a larger loss for a component only if clamping it leaves <half and less than clamping the other, with positive parent. Raw MLP clamp keeps live residual gain.",
    "716": "Parameter intervention on original side only. Zero the 256 input columns of layer 35 attention output projection for head 7, vs same-size 6 and 15. All positions, all downstream live. Restore exact parameters and require original layer output. For positive reliance require loss in target minus candidate greater than zero and greater than both controls in both gaps and contexts, also report strict losses, gains, ties, original rival, per-question effects. No inference of permanent storage or generality.",
    "717": "For each source compare source, early, all, allOff, clamped and serial branches by actual top ID and strict reciprocal reversals in originally asymmetric pairs. Original competitors are chosen independently for each wording and held fixed across arms. Report exact transpositions, losses and gains, maintain+block, question and block counts. Summarize descriptive overlaps, including allOff contributions conditional on failures of the early route. Full checkpoints and input order verified per job.",
}


@lru_cache(maxsize=1)
def stems():
    base = prev.prev.prev.prev.prev
    ref = base.previous
    old = ref.previous
    extra = [
        *prev.stems(),
        *prev.prev.stems(),
        *prev.prev.prev.stems(),
        *prev.prev.prev.prev.stems(),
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
            prev.prev.prev.prev.prev.variants(s)[c]
            for s in stems()[96 * b : 96 * (b + 1)]
        ]


def encode(tok, job):
    a = [Panel(k).encode(tok, job) for k in (0, 1)]
    return [a[k][n] for k, n in ROWS]


@lru_cache(maxsize=1)
def spec():
    parent = prev.spec()
    check(
        parent == json.loads((ROOT / "pivot-transit-inputs.json").read_bytes()), "prior"
    )
    return {
        "index": parent["index"],
        "previous": lab_plan.digest(parent),
        "plan": lab_plan.digest(PLAN),
        "pairs": lab_plan.digest(stems()),
    }


if __name__ == "__main__":
    with (ROOT / "pivot-crossroads-inputs.json").open("x") as f:
        print(json.dumps(spec(), indent=2), file=f)
