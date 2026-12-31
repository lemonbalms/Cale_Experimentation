"""Cross the final layer-38 input, four read groups and the layer-39 prefix."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_alphashift as original
from experiments.cale import pivot_scanwrites as prev
from experiments.cale.causal_stats import check

ROOT, bundle = original.ROOT, original.bundle
SEED, DRAWS, FAMILY = 778766, 10000, 65536
ROWS, TASKS, LETTERS = original.ROWS, original.TASKS, original.LETTERS
panels = original.panels
N = len(ROWS)
BLOCKS = tuple(tuple(range(j, j + 8)) for j in range(0, 32, 8))
CUTS = tuple(range(64))
WEIGHTS = tuple(f"drop{j}.{s}" for j in range(4) for s in (0, 1))
ARMS = ("native", *(f"m{k}" for k in CUTS), *WEIGHTS)
# 38 includes four direct computations, 32 route reads, eight masked and eight restored.
CALLS = tuple(
    N * (3 if i < 34 else 4 if i < 38 else 55 if i == 38 else 75) for i in range(40)
)
PLAN = {
    "previous": lab_plan.digest(prev.PLAN),
    "seed": SEED,
    "draws": DRAWS,
    "family": FAMILY,
    "rows": ROWS,
    "tasks": TASKS,
    "letters": LETTERS,
    "artifact": bundle.SHA,
    "arms": ARMS,
    "groups": BLOCKS,
    "calls": CALLS,
    "766": "Independent replication of 757 on 192 fresh sets, same ten rows. Only add the 60 component of the frozen 34-entrance direction. Natural output equals mask 63. Require Korean unique A losses on more distinct sets than matched English, both block means positive and exact paired p<.025/8 on the first three A-absent roles. Report retained losses, new errors, disjointness and initial accuracy. Never assume language as the sole variable.",
    "767": "Mask bits 0..3 exchange prefix-dependent final inputs to the 38 linear-attention output projection per recorded 8-head block. Capture high vs low prefixes separately for each 63 input. Bit 4 chooses the incoming final position at layer 38, bit 5 the prefix at 39. Recompute injection and MoE. Independently replay all four natural crosses exactly at 38. Require full low/high endpoints at 39. Test all proper subsets versus complements, primary mask 15 and converse 48. R>.5, complementary R<.5 and greater recovery. Report complete 720-order Shapley and choice changes.",
    "768": "For each 8-head block physically zero the corresponding 1024 input columns of layer-38 output projection for both executions at all positions. Restore from archived checkpoint for each block and require equality of weights and both residuals. Necessity statistic D=1-SSE(edited contrast,0)/SSE(original contrast,0). Require D>.5 and stronger than all three equal-count lesions on paired stem errors. Also require every lesioned unshifted row eligible with <=1 previously correct answer lost. Report weight energies. No single-head or general storage claims.",
    "769": "Per eligible role test A minus (B+C+D)/3 in thirds and A minus gold unless Afirst. Require both metrics and all three Korean A-absent roles for a common claim. Exact paired nonzero sign p<.025/65536 and positive mean per 96, block resampling 10000. Eligibility requires >=80/96 and >=17/24 with positive mean margin. Recount strict top-one, ties, preserved and introduced unique A losses. Test generalization on English separately.",
    "770": "The score and selection outcomes are distinct. Require all A loss events reproduced without extras to assert exact behavioral sufficiency on this sample. Compare A first, A last and U positions. Preserve failures and exclude no rows from tables.",
}


@lru_cache(maxsize=1)
def stems():
    reserve, extra, old = original.archive()
    exclude = old | {frozenset(w) for s in original.stems() for w in panels(s)}
    exclude.update(
        frozenset(w)
        for s in prev.stems()
        for c in (0, 2)
        for w in prev.diction.prev.variants(s)[c]
    )

    def fresh(s):
        if set(s).intersection(LETTERS) or any(
            frozenset(w) in exclude for w in panels(s)
        ):
            return ()
        return (panels(s),)

    return reserve.reserve(SEED, extra, layouts=fresh, expected=5)


def words(job, n):
    return [panels(s)[n % 5] for s in stems()[job::3]]


def labels(job, n):
    return [[ord(w[i]) - 33 for i in (0, 1, 5)] for w in words(job, n)]


def encode(tok, job):
    check(job in range(3), "job")
    enc = original.prev.p.diction.prev.templates.task.encode
    seq = []
    for n, (lang, role) in enumerate(ROWS):
        batch = []
        for word in words(job, n):
            v = enc(tok, word, ((TASKS[lang], ("", "")),))[0]
            check(
                len(v) == 64 and v[40:56:3] == [ord(c) - 33 for c in word], "positions"
            )
            if seq:
                check(v[58:] == seq[0][0][58:], "suffix")
            batch.append(v)
        seq.append(batch)
    check(len(seq) == N and all(len(a) == 64 for a in seq), "layout")
    check([tok.decode([ord(c) - 33]) for c in LETTERS] == list(LETTERS), "fixed tokens")
    return seq


@lru_cache(maxsize=1)
def spec():
    parent = prev.spec()
    check(
        parent == json.loads((ROOT / "pivot-scanwrites-inputs.json").read_bytes()),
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
    with (ROOT / "pivot-lettergate-inputs.json").open("x") as f:
        print(body, file=f)
