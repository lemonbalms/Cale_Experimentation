"""A frozen intervention on one instruction token, with unseen six-letter sets."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_diction as diction
from experiments.cale import pivot_last_reads as prev
from experiments.cale.causal_stats import check

ROOT = prev.ROOT
SEED, DRAWS, FAMILY = 778738, 10000, 4096
CUES = ("uppercase", "capital")
TOKENS = (38175, 6511)
LETTERS = "UCAD"
ROWS = tuple((ctx, n, u) for ctx, n in prev.ROWS for u in range(2))
CUTS = (2, 8, 16, 24, 32, 34, 36, 38, 39)
SITES = {
    "post": tuple(range(32, 40)),
    "body": tuple(range(40, 58)),
    "tail": tuple(range(58, 64)),
    "late": (58, 61),
    "first": (58,),
    "second": (61,),
    "markers": (59, 60),
    "early": (34, 38),
    "last": (63,),
}
START = {**{f"word{i}": i for i in CUTS}, **dict.fromkeys(SITES, 34)}
START.update(dict.fromkeys(("axis", "rest", "rotation", "mean"), 34))
ARMS = ("native", *START)
CALLS = tuple(len(ROWS) * (3 + sum(j <= i for j in START.values())) for i in range(40))
PLAN = {
    "previous": lab_plan.digest(prev.PLAN),
    "seed": SEED,
    "family": FAMILY,
    "draws": DRAWS,
    "tokens": TOKENS,
    "cues": CUES,
    "rows": ROWS,
    "targets": LETTERS,
    "sites": SITES,
    "start": START,
    "calls": CALLS,
    "738": "New 192 stems in two blocks, neither U nor C nor A nor D present. Vary only token 31. Compare U-C, U-(A+D)/2 and (A+D)/2-C between uppercase and capital. Require each difference positive in both blocks and adjusted positive sign tests. Report opposite tests too. All eight combinations of two contexts, wordings and questions for generalization. Earlier error stratum (second context, sequence, first) prespecified. Report full vocabulary ties and out-of-set U and C, gains/losses including originally wrong inputs, and matched unique transitions. Do not infer copying from error counts.",
    "739": "At each layer entrance after PLE swap only position 31 in both directions. Reversing the pair yields exactly the complementary 32:64 swap. Check earlier prefix, restoration, common decoder kwargs after PLE via full state replay at the first cut and every new partition. Score U-C recovery R=1-SSE(arm,donor)/SSE(native,donor). Require R above half, complementary R below half, greater than complement with sign tests and both block means, each direction separately. Test both possible dominant sides. Report all sampled crossings and block failures.",
    "740": "At entrance 34, apply identical gates to each SITES group and complement. For late specificity require late dominance and greater R than markers and early controls, in each direction. Report recovery to the paired word and to late itself separately. Report alternative winners alongside perfect donor match counts.",
    "741": "At 34 fit capital-minus-uppercase on the two newlines jointly using 32 other stems (64 placements) of opposite block, context, panel, list wording and question within the same shard. Send scalar projection, orthogonal remainder, equal-length 90-degree control and unscaled mean alone with corresponding sign. Store directions. For reuse require axis and mean each R>0.5 toward actual late swap, rest below half, axis and mean each above rest and rotation, every block and direction. Descriptive only due to shared donors. Never claim new inference without paired scoring for axis.",
    "742": "All baseline and location tests on 192 paired stem sums, exact nonzero one-sided sign p<.025/4096 with positive mean in both independent 96 blocks. 10000 paired bootstrap draws within blocks. Report per-context/wording/question, all panels and placements pooled by stem. Generalization requires all eight strata passing. Also require original accuracy >=80/96 in every group, >=17/24 with positive mean lead per quarter in both prompts for generalized behavior. Publish failures, keep sparse decisions descriptive. No transfer to other tasks or persistent storage inferred.",
}


@lru_cache(maxsize=1)
def stems():
    item = prev
    extra = []
    for _ in range(8):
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
    check(job in range(3), "shard")
    diction.prev.sites.lines.verify_tokens(tok)
    check([tok.decode([ord(l) - 33]) for l in LETTERS] == list(LETTERS), "letters")
    seq = []
    for ctx, n, u in ROWS:
        _, _, w, q = Panel(ctx).indices(n)
        template = diction.FRAMES[2 * ctx + w].replace(CUES[0], CUES[u])
        task = ((template, (("first", "last")[q], "last")),)
        words = strings(ctx, n, job)
        row = [diction.prev.templates.task.encode(tok, s, task)[0] for s in words]
        check(
            len(row) == 64
            and all(
                len(a) == 64
                and a[31] == TOKENS[u]
                and a[40:56:3] == [ord(k) - 33 for k in s]
                for a, s in zip(row, words, strict=True)
            ),
            "shape",
        )
        for delta, flag, site in [(1, u, 31), (2, q, 23), (4, w, 18)]:
            if flag:
                for a, b in zip(row, seq[-delta], strict=True):
                    check(
                        [k for k in range(64) if a[k] != b[k]] == [site],
                        "one difference",
                    )
        seq.append(row)
    return seq


@lru_cache(maxsize=1)
def spec():
    parent = prev.spec()
    check(
        parent == json.loads((ROOT / "pivot-last-reads-inputs.json").read_bytes()),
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
    with (ROOT / "pivot-initials-inputs.json").open("x") as f:
        print(body, file=f)
