"""Preregister which gated writes reach the final position before layer 36."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_entrysplit as old
from experiments.cale import pivot_routeatom as prev
from experiments.cale.causal_stats import check

ROOT, PAIRS, ROWS, ORIGINS, BASE, LEVELS, SHA = (
    old.ROOT,
    old.PAIRS,
    old.ROWS,
    old.ORIGINS,
    old.BASE,
    old.LEVELS,
    old.SHA,
)
SEED, COHORTS, DRAWS, FAMILY = 778821, 4, 10000, 4096
WRITES = ("att34", "mlp34", "att35", "mlp35")
# The two direct paths at 36/38 are always intact in the write factorial.
PARTS = {f"w{m}": m for m in range(16)}
GRID = {f"m{i}": old.GRID[f"m{i}"] for i in (0, 31)}
CORE, SPLIT, ROTATE = old.CORE, {}, {}
DIRECT = old.GRID["m3"]
MODES = {
    **GRID,
    **{f"m{i}": old.GRID[f"m{i}"] for i in (3, 7, 11, 23, 27)},
    **{k: DIRECT for k in PARTS},
    "rot11": DIRECT,
    "carry": DIRECT,
    "prefix": DIRECT,
    "undo": GRID["m31"],
}
ARMS = (*BASE, *(f"{k}.{a}" for k in MODES for a in BASE))
CALLS = tuple(
    len(ROWS)
    * (
        3
        + 3 * int(i >= 34)
        + 4 * int(i in (34, 35))
        + 4 * int(i == 35)
        + 4 * int(i in LEVELS)
        + 4 * len(MODES) * int(i >= 36)
    )
    for i in range(40)
)
# Test both insertions and complementary omissions, joint effects are not assumed additive.
BLOCKS = (1, 2, 4, 8, 3, 12, 5, 10)
COMPARISONS = (
    ("m11", "m3"),
    ("m11", "m7"),
    ("m11", "rot11"),
    ("m27", "m23"),
    ("m31", "m27"),
    ("m27", "m11"),
    ("carry", "prefix"),
    ("prefix", "carry"),
    ("m11", "carry"),
    ("m11", "prefix"),
    ("w3", "w12"),
    ("w12", "w3"),
    ("w5", "w10"),
    ("w10", "w5"),
    *((f"w{i}", "m3") for i in BLOCKS),
    *(("m11", f"w{15 - i}") for i in BLOCKS),
)
PLAN = {
    "previous": lab_plan.digest(prev.PLAN),
    "seed": SEED,
    "cohorts": COHORTS,
    "rows": ROWS,
    "writes": WRITES,
    "modes": MODES,
    "masks": PARTS,
    "arms": ARMS,
    "calls": CALLS,
    "tests": COMPARISONS,
    "archive": SHA,
    "draws": DRAWS,
    "family": FAMILY,
    "821": "Four independent 192-list cohorts excluded through 816. Repeat 806 on 768 sets without interim selection or optional stopping. Two English contexts, both wordings, both 58 backgrounds. Transplant 61 at 34 entrance. For matched low and high, require identical incoming 63 at 34. Record the actual post-gain writes of attention and MLP at 63 at 34 and 35. Re-add in native order and precision, validating each residual exactly.",
    "822": "Hold both direct routes of 806 switched. Switch each of the four frozen writes separately and jointly in both directions in a full factorial. Compare 34 vs 35, attention vs MLP, and each block vs direct only and omission. Exact restoration, complement sum before 36, zero and full replay through scores mandatory. Frozen writes are contributions at the boundary, not live independent mechanisms.",
    "823": "For live mediation rerun 35 after replacing only 63 at its entrance (carry) or only 61 and 62 (prefix). Hold the two direct routes switched and send only the resulting 63 at 36. Test both directions of carry vs prefix. Compare with the full 63 exchange, 62 exchange, and a 90 degree turn of the full 63 displacement at fixed pre-cast norm. Replicate 23 vs 27 and repair 62 after 27. Report ties and new errors before and after restoration.",
    "824": "For every listed comparison compute per-list paired squared error reduction toward the full opposite endpoint. Separately for the two competitors, two contexts, two backgrounds and both directions. R=1-SSE/total change, T uses forward minus reverse vs high minus low. Test R and T > .5 for each proper non-rotated transfer. A claimed write block needs both positive insertion and omission vs 3 and 11 in all 16 comparisons. No inferred selection from score effects.",
    "825": "Over all 768 sets pool within list across both contexts and backgrounds for primary choice utility (bidirectional strict matches minus new strict flips in either direction). Also test each of four cells; never call a pooled effect universal. Exact transfer requires positive support, no missing movements and no extras. Report winner/tie mismatches separately. For all tests exact one-sided nonzero signs p<.025/4096 with both 384-list means positive and every 192-list mean nonnegative. Fewer than 18 nonzero lists is insufficient. Report stratified 10000 paired bootstrap intervals. Require every natural endpoint at least 80 wins per 96, 17 and positive mean gold margin per 24 per stratum. Report failures. No claim of weight storage.",
}


def used():
    reserve, extra, exclude = prev.used()
    exclude.update(frozenset(q) for s in prev.stems() for q in prev.panels(s))
    return reserve, extra, exclude


def layouts(s):
    v = old.w.diction.prev.variants(s)
    return v[0], v[2]


@lru_cache(maxsize=1)
def stems():
    reserve, extra, exclude = used()

    def fresh(s):
        a = layouts(s)
        return (
            ()
            if any(
                frozenset(q) in exclude or set(old.w.orig.LETTERS).intersection(q)
                for pair in a
                for q in pair
            )
            else a
        )

    result = []
    for j in range(COHORTS):
        batch = reserve.reserve(SEED + j, extra, layouts=fresh, expected=2)
        exclude.update(frozenset(q) for s in batch for pair in layouts(s) for q in pair)
        result.extend(batch)
    return result


class Panel(old.Panel):
    def __init__(self, context, cohort):
        super().__init__(context)
        self.cohort = cohort

    def words(self, i):
        b, c, _, _ = self.indices(i)
        offset = self.cohort * 192 + b * 96
        return [
            old.w.diction.prev.variants(s)[c] for s in stems()[offset : offset + 96]
        ]


def encode(tok, job, cohort):
    check(cohort in range(COHORTS), "cohort")
    batches = [Panel(c, cohort).encode(tok, job) for c in (0, 1)]
    seq = [batches[c][n] for c, n in ROWS]
    check(
        len(seq) == 32
        and all(
            len(row) == 64 and all(len(a) == 64 and a[31] == 38175 for a in row)
            for row in seq
        ),
        "panels",
    )
    return seq


@lru_cache(maxsize=1)
def spec():
    parent = prev.spec()
    check(
        parent == json.loads((ROOT / "pivot-routeatom-inputs.json").read_bytes()),
        "prior",
    )
    return {
        "index": parent["index"],
        "previous": lab_plan.digest(parent),
        "plan": lab_plan.digest(PLAN),
        "pairs": lab_plan.digest(stems()),
    }


if __name__ == "__main__":
    body = json.dumps(spec(), indent=2)
    with (ROOT / "pivot-arrival-inputs.json").open("x") as f:
        print(body, file=f)
