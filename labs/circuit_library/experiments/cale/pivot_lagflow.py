"""Transfer row 61 into row 62 of two live causal filters, preserving shared context."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_lagtap as legacy
from experiments.cale import pivot_readpair as prev
from experiments.cale.causal_stats import check

w = legacy.w
ROOT, ROWS, ORIGINS, PAIRS, LEVELS = (
    legacy.ROOT,
    legacy.ROWS,
    legacy.ORIGINS,
    legacy.PAIRS,
    legacy.LEVELS,
)
SHA, BASE = legacy.SHA, legacy.BASE
SEED, DRAWS, FAMILY = 778786, 10000, 4096
FROZEN = tuple(f"m{i}" for i in range(16))
FREE = ("lag", "key", "value", "layer36", "turn", "undo")
PHYSICAL = ("row1", "rest", "all1", "reload")
MODES = (*FROZEN, *FREE, *PHYSICAL)
ARMS = (*BASE, *(f"{k}.{arm}" for k in MODES for arm in BASE))
# Four natural paths, a permutation and clean replay. A prefilter capture
# per natural path at 36 and 38. Every following path carries its own 62:64.
CALLS = tuple(
    len(ROWS)
    * (3 + 3 * int(i >= 34) + 4 * int(i in LEVELS) + 4 * len(MODES) * int(i >= 36))
    for i in range(40)
)
PLAN = {
    "previous": lab_plan.digest(prev.PLAN),
    "seed": SEED,
    "draws": DRAWS,
    "family": FAMILY,
    "rows": ROWS,
    "calls": CALLS,
    "arms": ARMS,
    "sha": SHA,
    "786": "192 new stems, disjoint from every prior panel through 781; same list/sequence word switch, two contexts, two 58 backgrounds. L and H differ only by the 61 input at layer 34. Keep the natural endpoints. In both directions recompute the real convolution and replace only its K,V output at 62 before the scan. Capture the four input rows 59..62. Verify the shared first two rows, exact natural capture, scan delivery and no earlier residual change for local edits.",
    "787": "Four crossed bits select the opposite endpoint at input 61,62 of layer 36 then 61,62 of 38 for row 62 alone. Unselected fields are clamped to their own endpoint, including 38 row 62. Downstream residuals propagate. Both fields switched must exactly reproduce the opposite K,V there. Check the float32 sum of the four products with saved lag 1 then SiLU cast to BF16 against both native and crossed raw outputs. Report mismatch, do not assume exactness. Measure both directions on natural and within-all-four endpoints; compute 24-order mean marginal R and 61 vs 62 interaction.",
    "788": "Free transfer replaces prefilter lag 1 only. Let current 62 vary downstream at 38. Compare 36 alone, 38 alone (m4), K only, V only, and pairwise 90-degree rotation of the prefilter displacement at fixed pre-cast norm. Compare free lag vs m5 clamped and note BF16 norm ratios. Undo returns the entire layer and scores exactly. Require free R>.5, R lead over rotation, and T>.5 for recovered contrast from forward and reverse transfers, separately vs matched no-change baselines. For m5 and m10 require R>.5, opposite below .5 and R lead. Require both directions in all eight cells.",
    "789": "Re-run 771 lag-one coefficient deletion at 62 only, everywhere, everywhere except 62 and physical archive reload in both layers. Quantify D,T, lost lower winners and rescues. Require D>.5 and eligible edited baseline with at most one lost win per stratum for selective deletion. Repeat the projection of loss along the original effect and nonadditivity across locations. Distinguish a destructive deletion from a restricted change. Check all stored weights and replay every lower and upper endpoint.",
    "790": "Exact one-sided paired signs on per-stem sums of squared-error differences, p<.025/4096, both means positive. 10000 stratified paired resamples, same original eligibility as 771. Eight cells = two contexts by backgrounds by rivals. Report choice changes in each direction relative to the untouched start, accounting for ties and extras. Require at least one and all strict movements matched with no new ones for exact transfer. Only with all tests across cells make a common claim. No inference of stored task knowledge from a one-step calculation.",
}


def used():
    reserve, extra, exclude = prev.used()
    exclude.update(frozenset(q) for s in prev.stems() for q in prev.panels(s))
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
        parent == json.loads((ROOT / "pivot-readpair-inputs.json").read_bytes()),
        "prior",
    )
    return {
        "index": parent["index"],
        "previous": lab_plan.digest(parent),
        "plan": lab_plan.digest(PLAN),
        "pairs": lab_plan.digest(stems()),
    }


if __name__ == "__main__":
    with (ROOT / "pivot-lagflow-inputs.json").open("x") as f:
        print(json.dumps(spec(), indent=2), file=f)
