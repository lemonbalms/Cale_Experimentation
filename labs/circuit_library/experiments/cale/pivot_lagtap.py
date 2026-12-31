"""Test whether a one-step filter is required at the next row or across all rows."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_lettergate as prev
from experiments.cale.causal_stats import check

w = prev.prev
ROOT, ROWS, ORIGINS, PAIRS, LEVELS = w.ROOT, w.ROWS, w.ORIGINS, w.PAIRS, w.LEVELS
SHA = "161fe58f04c975170bfcf991077ec504455aed69dd5c73db9944c9f64b873ce4"
SEED, DRAWS, FAMILY = 778771, 10000, 4096
BASE = ("native", *ORIGINS)
# lag, edited rows, channels, levels
CUTS = {
    **{f"row{lag}": (lag, "row", "kv", LEVELS) for lag in range(4)},
    **{f"all{lag}": (lag, "all", "kv", LEVELS) for lag in range(4)},
    "rest": (1, "rest", "kv", LEVELS),
    "key": (1, "row", "k", LEVELS),
    "value": (1, "row", "v", LEVELS),
    "turn": (1, "row", "rotate", LEVELS),
    "L36": (1, "row", "kv", (36,)),
    "L38": (1, "row", "kv", (38,)),
    "reload": (1, "all", "reload", LEVELS),
}
HISTORY = (63, 51, 12, 48, 15, -51, 17, 34, 1, 2, 16, 32)
ARMS = (
    *BASE,
    *(f"{k}.{a}" for k in CUTS for a in BASE),
    *(f"{bg}.{m}" for bg in PAIRS for m in HISTORY),
)


def cost(i):
    # Native, permuted, restored, then natural prefixes + each weight experiment.
    # At each edited layer, 4 captures per background and one matched history replay.
    return (
        3
        + 3 * int(i >= 34)
        + int(i >= 36)
        * (len(BASE) * len(CUTS) + len(PAIRS) * (len(HISTORY) + 4 * int(i in LEVELS)))
    )


CALLS = tuple(len(ROWS) * cost(i) for i in range(40))
PLAN = {
    "previous": lab_plan.digest(prev.PLAN),
    "seed": SEED,
    "draws": DRAWS,
    "family": FAMILY,
    "rows": ROWS,
    "arms": ARMS,
    "cuts": CUTS,
    "calls": CALLS,
    "archive": SHA,
    "771": "Disjoint 192 stems with the 761 paired list and sequence layouts, 2 contexts, both backgrounds. Recheck the 61/62 K+V transfer (51), rates (12), same-length activation rotation (-51), history (63) and reciprocal site arms (48 vs 15). Require R>.5, complement R<.5, R lead, and for 51 beat rotation, separately to natural and history endpoints. Describe isolated keys, values, signed cosines and joint nonadditivity.",
    "772": "Audit the true convolution at 36,38 after a sole change at 61. At 62 quantify how many K and V entries differ, after zeroing each tap and after archive restoration. Require differences in each group in every pair. Only lag 1 should remove all. Verify the scan receives exactly the emitted QKV. Replay both complete filter outputs from an independently exported private 24576-byte BF16 archive.",
    "773": "For unrestricted original and edited trajectories separately, ablate K,V coefficients in both layers across all positions or only at 62, once per lag. Retain all other computations. For lag 1 also intervene on the complement of row 62, each layer or field at row 62, rotate coefficients by 90 degrees in pairs, and delete then reload the archive in both layers. Require exact restoration throughout and the same logits. Zero on all rows except 62 uses restored coefficients there.",
    "774": "D=1-SSE(edited effect,0)/SSE(native effect,0) and T=1-SSE(edited effect,native effect)/SSE(native effect,0). Primary deletion at 62 and secondary all-row deletion each require D>.5 and D greater than all three matched-count lag controls. Also require both original and edited lower endpoints meet the 761 eligibility criteria and at most 1 previously correct loss per 96-set stratum for specificity. Compare 62 vs all other rows, 36 vs 38, K vs V on D. Require T restored only at 62 >.5 and better than full deletion for conditional rescue. Compare rotation vs original on contrast error. Matched coefficient norm does not imply matched activation norm.",
    "775": "Paired nonzero one-sided p<.025/4096 with positive means in both blocks, 10000 paired stem resamples stratified by block. General claims require all 8 conditions across the two rivals. Exact choice recovery also requires both endpoints of every strict top change and no new changes. Count ties, lost correct items, gains and reversals. A direct filter dependency alone is not evidence of behavioral necessity or storage.",
}


def used():
    reserve, extra, old = prev.original.archive()
    exclude = old | {
        frozenset(q)
        for item in (prev.original, prev)
        for s in item.stems()
        for q in item.panels(s)
    }
    exclude.update(
        frozenset(q)
        for s in w.stems()
        for c in (0, 2)
        for q in w.diction.prev.variants(s)[c]
    )
    return reserve, extra, exclude


@lru_cache(maxsize=1)
def stems():
    reserve, extra, exclude = used()

    def fresh(s):
        layouts = w.diction.prev.variants(s)
        a = layouts[0], layouts[2]
        return (
            ()
            if any(
                frozenset(q) in exclude or set(w.orig.LETTERS).intersection(q)
                for row in a
                for q in row
            )
            else a
        )

    return reserve.reserve(SEED, extra, layouts=fresh, expected=2)


class Panel(w.Panel):
    def words(self, i):
        b, c, _, _ = self.indices(i)
        return [w.diction.prev.variants(s)[c] for s in stems()[96 * b : 96 * (b + 1)]]


def encode(tok, job):
    encoded = [Panel(c).encode(tok, job) for c in (0, 1)]
    seq = [encoded[c][n] for c, n in ROWS]
    check(
        len(seq) == 32
        and all(
            len(row) == 64 and all(len(a) == 64 and a[31] == 38175 for a in row)
            for row in seq
        ),
        "panel",
    )
    return seq


@lru_cache(maxsize=1)
def spec():
    parent = prev.spec()
    check(
        parent == json.loads((ROOT / "pivot-lettergate-inputs.json").read_bytes()),
        "prior",
    )
    return {
        "index": parent["index"],
        "previous": lab_plan.digest(parent),
        "plan": lab_plan.digest(PLAN),
        "pairs": lab_plan.digest(stems()),
    }


if __name__ == "__main__":
    with (ROOT / "pivot-lagtap-inputs.json").open("x") as f:
        print(json.dumps(spec(), indent=2), file=f)
