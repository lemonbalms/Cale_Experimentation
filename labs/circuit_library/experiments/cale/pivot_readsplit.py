"""Does a specific layer-38 read, rather than a low initial margin, predict A errors?"""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_lagtap as prev
from experiments.cale.causal_stats import check

w = prev.prev
ROOT, bundle, ROWS, N, LETTERS, TASKS, panels = (
    w.ROOT,
    w.bundle,
    w.ROWS,
    w.N,
    w.LETTERS,
    w.TASKS,
    w.panels,
)
SEED, DRAWS, FAMILY = 778776, 10000, 65536
SPLIT = tuple(
    f"{mode}{j}.{side}"
    for mode in ("last", "prefix")
    for j in range(4)
    for side in (0, 1)
)
# Each input picks one changed head with identical projection width. The remainder
# is compared against the same full 63 endpoint. 16 and 32 travel with the head.
SINGLE = tuple(f"{mode}{j}" for mode in ("add", "omit") for j in range(32))
ARMS = (*w.ARMS, *SPLIT, *SINGLE)
# Extra reads at 38: 16 split projections, 4 crossed captures and 64 head patches.
CALLS = (
    *w.CALLS[:38],
    w.CALLS[38] + N * (len(SPLIT) + 4 + len(SINGLE)),
    w.CALLS[39] + N * (len(SPLIT) + len(SINGLE)),
)
PLAN = {
    "previous": lab_plan.digest(prev.PLAN),
    "seed": SEED,
    "draws": DRAWS,
    "family": FAMILY,
    "rows": ROWS,
    "arms": ARMS,
    "calls": CALLS,
    "artifact": bundle.SHA,
    "776": "New 192 sets disjoint from every prior panel. Repeat 766, test Korean 49 vs 14 as the only primary mask pair. Require all six eligible score cells with R>.5, R(other)<.5, and superiority. Independent English assessment. No substitute mask. Require a nonempty exact match to every previously correct item newly lost to unique A with no extras to claim behavioral sufficiency. Test Korean A losses vs English as in 766.",
    "777": "Physically delete each group of 1024 projection columns over all positions and restore. Separately set exactly those projection inputs to zero at the last row or on the entire prefix. Require bitwise identity to the corresponding rows from the full weight lesion and intact model before passing through 39. D>.5, above the three equal-width controls within scope and opposite scope at same group. Both native and lesioned baseline eligible and at most one baseline loss per row.",
    "778": "Separate exploratory single-head experiment. Exchange one of 32 prefix-dependent final reads with 38 incoming last state and 39 prefix both shifted (add), and test the complement with neither shifted (omit). Compare each to 48 and the other 31 heads. To single out one head require dominance vs its complement, improvement over 48 and all 31 matched single alternatives. Report full-panel ranking without substituting another primary test.",
    "779": "Separate score and decision margin. Descriptive A-absent native wins grouped by initial gold minus A (<=4, >4 to 6, >6) and separately by lead over strongest other token with same bins. The 4 cutoff is motivated by 766. No filter on shifted outcomes. Check a frozen prior prediction: the per-language and role mean A minus gold increase in 766 exceeds the native gold-A gap. Predict strict A losses from this inequality only. Count false positives, misses, ties. Never use shifted labels in making predictions.",
    "780": "As in 766, test A minus mean BCD and A minus gold unless Afirst. Nonzero exact paired signs, means positive in each 96, p<.025/65536 except the single matched English A loss test uses .025/8. 10000 paired resamples by blocks. No common claim without all 3 absent roles x 2 metrics and eligibility at least 80/96,17/24 and positive mean winning margin by quarter. Separate observed loss replication from transfer of scores.",
}


@lru_cache(maxsize=1)
def stems():
    reserve, extra, exclude = prev.used()
    exclude.update(
        frozenset(q)
        for s in prev.stems()
        for c in (0, 2)
        for q in prev.w.diction.prev.variants(s)[c]
    )

    def fresh(s):
        if set(s).intersection(LETTERS) or any(
            frozenset(q) in exclude for q in panels(s)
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
    enc = w.original.prev.p.diction.prev.templates.task.encode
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
        parent == json.loads((ROOT / "pivot-lagtap-inputs.json").read_bytes()),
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
    with (ROOT / "pivot-readsplit-inputs.json").open("x") as f:
        print(body, file=f)
