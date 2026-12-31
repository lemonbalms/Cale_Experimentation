"""Factor the change from position 61 into the last convolution and prior scan."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_relays as prev
from experiments.cale.causal_stats import check

ROOT, diction, LETTERS = prev.ROOT, prev.diction, prev.LETTERS
SEED, DRAWS, FAMILY = 778749, 10000, 16384
ROWS = prev.prev.prev.ROWS
ORIGINS = {"first": (58,), "second": (61,), "joint": (58, 61)}
PAIRS = {"n": ("native", "second"), "f": ("first", "joint")}
LEVELS = (34, 36, 38)


# Each layer gets two bits. The first sends the final convolution row, the
# second sends everything else caused by the change at 61 before the final row.
def width(i):
    return 4 ** sum(j <= i for j in LEVELS)


def label(bg, k):
    return f"{bg}.{k}"


ARMS = ("native", *ORIGINS, *(label(bg, k) for bg in PAIRS for k in range(64)))
CALLS = tuple(
    len(ROWS) * (3 + (len(ORIGINS) + len(PAIRS) * width(i) if i >= 34 else 0))
    for i in range(40)
)
PLAN = {
    "prev": lab_plan.digest(prev.PLAN),
    "seed": SEED,
    "levels": LEVELS,
    "rows": ROWS,
    "pairs": PAIRS,
    "sites": ORIGINS,
    "arms": ARMS,
    "calls": CALLS,
    "draws": DRAWS,
    "family": FAMILY,
    "reservation": "Check only the two emitted distinct-endpoint panels, against all past panels including repeated endpoints. No inference or test uses repeated endpoints.",
    "749": "Independent 192 six-letter stems, no UCAD. Switch token 18 list/sequence, uppercase fixed. Replicate 732's two backgrounds for 34-entrance second newline. At each of layers 34,36,38 only position 61 may switch at the layer input. Position 62 and the rest of the prefix stay at that layer's low background. Token 63 carries the route's own prior output. At 35,37,39 use the low prefix. All 64 settings observed.",
    "750": "Split the live 61 change into final convolution QKV at position 63 (low bit) and prior scan history including changes to writes at 61 and 62 (high bit). Keep the natural final gate and current residual. Verify same prefilter input except position 61 and same g,beta outside 61. Recover both intact endpoints, check last score identity of all-off to low. Load independent source filter. Zero lag two and compare removal of lag three as a matched negative control on paired last filter activations. Restore exact filter and final output. Do not infer effects on decisions from the filter check.",
    "751": "For fixed gold minus inward and gold minus far competitors, two contexts and two backgrounds, measure R=1-SSE(route,high)/SSE(low,high). Also measure R to the restricted 36+38 path with 34 off, and to 34+36+38 with all six bits. For each target test all nonempty proper subsets of its mask against the remaining bits. Require recovery over half, complement below half and greater recovery, each by corrected one-sided sign tests on paired stem sums with both block means positive. For high use all six bits and also compare 36+38 submasks to their complement within 36+38. No full-path dominance claim from restricted target alone.",
    "752": "Recompute all winners, ties, gains, losses, reversed correctness pairs and matched reversals with false positives. Exact order-average contributions of all six bits; report R change with and without 34 for the 36+38 convolution, history and both. Descriptive only. Threshold .025/16384, 10000 stratified paired bootstrap replicates as 732. Accuracy >=80/96 and >=17/24 and mean gold margin above zero in each quarter. Generalization requires all eight tests (two contexts x two fixed rivals x two backgrounds). No language-wide or storage claim.",
}


@lru_cache(maxsize=1)
def stems():
    item = prev
    extra = []
    for _ in range(10):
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
        variants = item.variants(s)
        a = (variants[0], variants[2])
        return (
            ()
            if any(
                frozenset(w) in exclude or set(LETTERS).intersection(w)
                for row in a
                for w in row
            )
            else a
        )

    return ref.reserve.reserve(SEED, extra, layouts=fresh, expected=2)


class Panel(prev.Panel):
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
        parent == json.loads((ROOT / "pivot-relays-inputs.json").read_bytes()),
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
    with (ROOT / "pivot-scanways-inputs.json").open("x") as f:
        print(body, file=f)
