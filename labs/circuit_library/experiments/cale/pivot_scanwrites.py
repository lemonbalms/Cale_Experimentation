"""Separate the two earlier updates and their key, value, decay and write rates."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_alphashift as prev
from experiments.cale import pivot_scanways as orig
from experiments.cale.causal_stats import check

ROOT, diction, ROWS, ORIGINS, PAIRS = (
    orig.ROOT,
    orig.diction,
    orig.ROWS,
    orig.ORIGINS,
    orig.PAIRS,
)
SEED, DRAWS, FAMILY = 778761, 10000, 16384
LEVELS = (36, 38)
# Positions 61 and 62 index the rows seen by the scan, after convolution.
FIELDS = ((61, "k"), (61, "v"), (61, "g"), (61, "beta"), (62, "k"), (62, "v"))
GROUPS = {
    "sites": ("36.61", "36.62", "38.61", "38.62"),
    "kinds": ("keys", "values", "decay", "beta"),
}


def pair(mask, kind):
    if kind == "sites":
        return tuple(
            (15 if mask & (1 << j) else 0) | (48 if mask & (2 << j) else 0)
            for j in (0, 2)
        )
    check(kind == "kinds", "family")
    b = sum(x for j, x in enumerate((17, 34, 4, 8)) if mask & (1 << j))
    return b, b


GRID = {k: tuple(pair(i, k) for i in range(16)) for k in GROUPS}
SINGLES = (1, 2, 16, 32)
LOCAL = tuple((x, x) for k in (*SINGLES, 3) for x in (k, 63 ^ k))
EXACT = tuple(dict.fromkeys([a for rows in GRID.values() for a in rows] + list(LOCAL)))
# For the same shapes and magnitudes, rotate each displacement within K/V channels.
# Never rotate gate values; g must stay non-positive and beta between zero and one.
ROTATED = (1, 2, 16, 32, 17, 34, 3, 48, 51)
ROUTES = EXACT + tuple((-k, -k) for k in ROTATED)
PREFIX = tuple(dict.fromkeys(a for a, _ in ROUTES))


def label(bg, route):
    return f"{bg}.{route[0]}.{route[1]}"


ARMS = ("native", *ORIGINS, *(label(bg, k) for bg in PAIRS for k in ROUTES))


def cost(i):
    if i < 34:
        return 3
    base = 3 + len(ORIGINS)
    if i < 36:
        return base
    count = len(PREFIX) if i < 38 else len(ROUTES)
    # Each active layer uses two captures, a matched reference history and one restored input per background.
    return base + len(PAIRS) * (count + 4 * int(i in LEVELS))


CALLS = tuple(len(ROWS) * cost(i) for i in range(40))
PLAN = {
    "prev": lab_plan.digest(prev.PLAN),
    "seed": SEED,
    "fields": FIELDS,
    "levels": LEVELS,
    "rows": ROWS,
    "arms": ARMS,
    "masks": GRID,
    "calls": CALLS,
    "draws": DRAWS,
    "family": FAMILY,
    "761": "New 192 sets with the same two distinct-end panels and two 34-input newline swaps as 749. Natural high endpoint, low and full 36+38 history matched to prior implementation. Only the final position travels. Send post-convolution 61/62 key and value, log decay and write rate. Validate 62 rates unchanged. No changes to final row. Verify replacing the six fields recovers prior history, and restoring all six reproduces the low operation at identical last input at both layers.",
    "762": "Full factorial over four writes (61 vs 62 independently in 36,38); full factorial over field kinds (keys,values,decay,write rate) tied across layers, plus individual position-specific keys/values with reciprocal omissions. Every nonempty proper subset vs complement: recovery R>.5, complementary R<.5 and advantage, all on stem errors. R measured against full history and separately the unrestricted second-newline effect. Shapley over 24 orders of each factorization.",
    "763": "For each K/V-only mask with an orthogonal control require gain above that control toward both targets separately. Rotate corresponding displacement at each position and head by 90 degrees before BF16 casting. Check same pre-cast length and no overlap, report realized norms. Matched number of coordinates; no interpretation as equal operator strength after normalization. Decay vs beta same positions and sizes. Do not infer per-weight storage.",
    "764": "For each of two fixed competitors, two contexts, two backgrounds, require both block means positive and exact one-sided nonzero sign tests p<.025/16384. Require eligible native accuracy 80/96 per block and 17/24 plus positive mean margin every quarter. Conditional intervals from 10000 paired resamples of 192 stems within blocks. No claims across contexts without all eight conditions. Full-vocabulary single wins, rank changes and matched reversals are descriptive.",
    "765": "A second target and control arm cannot substitute for changed answers. Report matched, induced, gained, lost and tied choices vs each target and exact matched reversals in addition to score restoration. Compare full history endpoint to earlier experiment. No selection of a panel or masks after evaluation.",
}


@lru_cache(maxsize=1)
def stems():
    reserve, extra, old = prev.archive()
    exclude = old | {frozenset(w) for s in prev.stems() for w in prev.panels(s)}

    def fresh(s):
        variants = diction.prev.variants(s)
        a = variants[0], variants[2]
        return (
            ()
            if any(
                frozenset(w) in exclude or set(orig.LETTERS).intersection(w)
                for row in a
                for w in row
            )
            else a
        )

    return reserve.reserve(SEED, extra, layouts=fresh, expected=2)


class Panel(orig.Panel):
    def words(self, i):
        b, c, _, _ = self.indices(i)
        return [diction.prev.variants(s)[c] for s in stems()[96 * b : 96 * (b + 1)]]


def encode(tok, job):
    check(all(Panel(c).indices(n)[1] in (0, 2) for c, n in ROWS), "reserved panels")
    encoded = [Panel(c).encode(tok, job) for c in (0, 1)]
    out = [encoded[c][n] for c, n in ROWS]
    check(
        len(out) == 32
        and all(
            len(row) == 64 and all(len(a) == 64 and a[31] == 38175 for a in row)
            for row in out
        ),
        "uppercase",
    )
    return out


@lru_cache(maxsize=1)
def spec():
    parent = prev.spec()
    check(
        parent == json.loads((ROOT / "pivot-alphashift-inputs.json").read_bytes()),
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
    with (ROOT / "pivot-scanwrites-inputs.json").open("x") as f:
        print(body, file=f)
