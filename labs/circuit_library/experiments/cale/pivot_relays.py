"""Distinguish two role tokens, their neighbors and fixed cross-prompt changes."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_initials as prev
from experiments.cale.causal_stats import check

ROOT, ROWS, LETTERS = prev.ROOT, prev.ROWS, prev.LETTERS
diction = prev.diction
SEED, DRAWS, FAMILY = 778745, 10000, 16384
# In every shard use exactly the same archived 64 pairs per source. No fitting on test stems.
DONORS = ((0, 1), (1, 2))
SOURCE = tuple(prev.ROWS.index((ctx, n, u)) for ctx, n in DONORS for u in range(2))
GROUPS = ((59,), (60,), (58, 61), (62, 63))
PAIR = (59, 60)
SITES = {
    f"m{i}": tuple(
        sorted(k for j, group in enumerate(GROUPS) if i & (1 << j) for k in group)
    )
    for i in range(1, 16)
}
EDITS = ("mean", "negative", "rotation", "swap", "axis", "rest", "sum")
FIXED = tuple(f"{s}.{k}" for s in ("far", "same") for k in EDITS)
ARMS = ("native", *SITES, *FIXED)
N = len(SOURCE) + len(ROWS)
CALLS = tuple(3 * N + int(i >= 34) * len(ROWS) * (len(ARMS) - 1) for i in range(40))
PLAN = {
    "prev": lab_plan.digest(prev.PLAN),
    "seed": SEED,
    "groups": GROUPS,
    "sources": SOURCE,
    "draws": DRAWS,
    "family": FAMILY,
    "rows": ROWS,
    "arms": ARMS,
    "calls": CALLS,
    "745": "192 unseen sets, no UCAD, same balanced 8 strata as 738. Primary is second context sequence first. Measure both uppercase-to-capital and reverse. Layer 34 entrance, all 16 subsets of {59},{60},{58,61},{62,63}. Native, tail, reverse and complement. Report all winners/gains/losses and U mistakes incl. new. Whole vocabulary, ties fail. R=1-SSE(edit,target)/SSE(native,target). Test U-C, gold-U, gold-inward with target actual word swap. Primary claim joint (59+60) R>.5 beating both neighbor pairs and complementary ALL other positions below .5, both directions. Test selectivity by gold-U R>.5 and gold-inward R<.5.",
    "746": "Within the joint swap and separately within the tail: for each of 59 and 60, require R>.5, R without it <.5 and better than the other singleton, both directions, both U-C and gold-U. Compare all four tail group Shapley contributions to R and signed interaction R(59+60)-R(59)-R(60), descriptively. No selection based on new scores.",
    "747": "Two frozen 34 entrance means (capital minus uppercase), extracted once each from job 0, block 0 panel 0 of 738 first list-last and second sequence-first. No test data in either vector. Require identical vectors across shards and archived logits. Apply each and its negation, 90-degree rotation and swapped sites. Paired oracle decomposition into axis, residual and exact sum before casting. Each mean R>.5 vs actual joint and above negative, rotation, swapped sites and rest; axis R>.5, above rotation, rest R<.5. Each in both directions on U-C and gold-U. Test actual whole-word transfer separately. Never conflate paired axis and standalone mean. Matched wording source and far source individually. No inference of weight storage.",
    "748": "For 745-747 with fixed donors: per stratum, combine paired squared error improvements across both panels and both placements per stem. Exact nonzero positive sign tests p<.025/16384 AND positive mean per 96 block. R and conditional 95% intervals via 10000 paired resamples stratified by block. Eligibility >=80/96 and >=17/24 with positive average gold margin in every quarter for both prompts as in 738. Report every failure. Generalization requires all 8 strata. Rare choices and interactions descriptive only.",
}


@lru_cache(maxsize=1)
def stems():
    item = prev
    extra = []
    for _ in range(9):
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
        return (
            ()
            if any(
                frozenset(w) in exclude or set(LETTERS).intersection(w)
                for row in a
                for w in row
            )
            else a
        )

    return ref.reserve.reserve(SEED, extra, layouts=fresh)


class Panel(prev.Panel):
    def words(self, i):
        b, c, _, _ = self.indices(i)
        return [diction.prev.variants(s)[c] for s in stems()[96 * b : 96 * (b + 1)]]


def strings(ctx, n, job):
    return [w for pair in Panel(ctx).words(n)[job::3] for w in pair]


def encode(tok, job):
    prior = prev.encode(tok, 0)
    check(
        lab_plan.digest(prior)
        == json.loads((ROOT / "pivot-initials-tokens.json").read_bytes())[0],
        "donor tokens",
    )
    old = [prior[n] for n in SOURCE]
    seq = []
    check(job in range(3), "job")
    for ctx, n, u in ROWS:
        _, _, w, q = Panel(ctx).indices(n)
        template = diction.FRAMES[2 * ctx + w].replace(prev.CUES[0], prev.CUES[u])
        task = ((template, (("first", "last")[q], "last")),)
        row = []
        for word in strings(ctx, n, job):
            t = diction.prev.templates.task.encode(tok, word, task)[0]
            ref = prior[len(seq)][0]
            check(
                len(t) == 64
                and all(t[k] == ref[k] for k in range(64) if k not in range(40, 56, 3))
                and t[40:56:3] == [ord(c) - 33 for c in word],
                "only list",
            )
            if u:
                twin = seq[-1][len(row)]
                check([k for k in range(64) if t[k] != twin[k]] == [31], "one word")
            row.append(t)
        check(len(row) == 64, "size")
        seq.append(row)
    check(len(old + seq) == N and tok.decode([old[0][0][60]]) == "assistant", "role")
    return old + seq


@lru_cache(maxsize=1)
def spec():
    parent = prev.spec()
    check(
        parent == json.loads((ROOT / "pivot-initials-inputs.json").read_bytes()),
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
    with (ROOT / "pivot-relays-inputs.json").open("x") as f:
        print(body, file=f)
