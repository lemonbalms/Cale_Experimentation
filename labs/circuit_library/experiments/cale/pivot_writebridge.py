"""Close the cut from position 61 to the two remaining positions at layers 36–39."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_lagflow as prior
from experiments.cale import pivot_readbasis as prev
from experiments.cale.causal_stats import check

w = prior.w
ROOT, ROWS, ORIGINS, PAIRS, LEVELS = (
    prior.ROOT,
    prior.ROWS,
    prior.ORIGINS,
    prior.PAIRS,
    prior.LEVELS,
)
SHA, BASE = prior.SHA, prior.BASE
SEED, DRAWS, FAMILY = 778796, 10000, 4096

# Five switches, always interpreted as donor-side assignments.
# Last switch contains every remaining entry into rows 62:64.
GROUPS = (
    ("v62",),
    ("k61", "v61"),
    ("k62",),
    ("rates",),
    ("early", "other", "q62", "end"),
)
CORE = frozenset(k for group in GROUPS for k in group)
GRID = {
    f"m{m}": tuple(k for j, gr in enumerate(GROUPS) if m & (1 << j) for k in gr)
    for m in range(32)
}
SPLIT = {
    label: tuple(sorted(use))
    for k in (*GROUPS[4], "k61", "v61")
    for group in [{k} | ({"v62"} if k in GROUPS[1] else set())]
    for label, use in ((k, group), ("no_" + k, CORE - group))
}
ROTATE = {"rot1": 1, "rot3": 3, "rot7": 7}
MODES = {
    **GRID,
    **SPLIT,
    **{k: GRID[f"m{m}"] for k, m in ROTATE.items()},
    "undo": GRID["m31"],
}
ARMS = (*BASE, *(f"{k}.{arm}" for k in MODES for arm in BASE))
FOCUS = (1, 2, 3, 5, 7, 11, 15)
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
    "edges": MODES,
    "sha": SHA,
    "focus": FOCUS,
    "796": "192 new stems disjoint through 791, same 18 list vs sequence and 34.61 newline change, both 58 backgrounds. Close the boundary of rows 62:64 from layer 36 onward in both directions. Keep prefix through 60 shared. Each layer sees the current suffix. Check both no-op and all-on against natural suffix at every layer, undo and permutation, and independent forward and reverse complements after every block.",
    "797": "Switch 1=lag-one V62, 2=K,V write at 61, 4=lag-one K62, 8=g and beta at 61 at layers 36 and 38. 16=remaining inputs: early suffix entering 36, position 61 entering layers 37 and 39, and 61 to Q62 and QKV63 in 36 and 38. Recompute K,V at 62 from live current input and archived lag with pre-SiLU rounding, verify native implementation. Scope direct write to scan, do not carry its local residual independently into the next layer.",
    "798": "Measure all 32 combinations, each remaining route on its own and as a last addition, and V62 with K61 or V61 alone. Rotate the post-filter displacement of 1,3,7 by 90 degrees within consecutive channel pairs around the same live receiver, check exact pre-cast norm and report BF16 drift. Include both directions, original and permuted, and exact full removal of injected changes.",
    "799": "Gold minus inward or far rival, per context and background. For each focus mask require R>.5, complement below .5, lead, and where available superiority to rotation, both ways. Also require T>.5 for joint contrast reversal. Test incremental R gains 3>1,3>2,7>5,7>3,15>7,11>3; compare 3 to either split. Contrast differences against what adding singles would predict, all order-averaged contributions, and separate dissection of residual group are descriptive.",
    "800": "Per-stem aggregated SSE differences. Nonzero one-sided paired signs p<.025/4096 with positive means in both 96-stem strata. Ten thousand paired resamples stratified by block. Require all eight cells, both endpoints eligible as in 786. Score sufficiency, reversal and exact behavior are distinct. For exact transfer require nonempty strict changes, both directions on every affected input and no extras. Report rescued and lost cases when adding row 61; separate input and stem counts, ties and rotations. No storage claim from closure.",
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
        parent == json.loads((ROOT / "pivot-readbasis-inputs.json").read_bytes()),
        "prior",
    )
    return {
        "index": parent["index"],
        "previous": lab_plan.digest(parent),
        "plan": lab_plan.digest(PLAN),
        "pairs": lab_plan.digest(stems()),
    }


if __name__ == "__main__":
    with (ROOT / "pivot-writebridge-inputs.json").open("x") as f:
        print(json.dumps(spec(), indent=2), file=f)
