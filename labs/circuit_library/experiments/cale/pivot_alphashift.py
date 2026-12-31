"""Confirm Korean A responses on unseen sets and trace their transmission."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_portage as prev
from experiments.cale.causal_stats import check

bundle, ROOT = prev.bundle, prev.ROOT
SEED, DRAWS, FAMILY = 778757, 10000, 4096
ROLES = ("absent", "Ufirst", "Ulast", "Afirst", "Alast")
ROWS = tuple((lang, role) for lang in ("ko", "en") for role in ROLES)
TASKS = {k: prev.TASKS[k] for k in ("ko", "en")}
N = len(ROWS)
CUTS = tuple(range(35, 40))
FIXED = (
    "native",
    "mean",
    "only59",
    "only60",
    "negative",
    "rotation",
    "swap",
    "scaled60",
    "minus60",
    "orth60",
)
ARMS = FIXED + tuple(f"{side}{i}" for i in CUTS for side in ("last", "prefix"))
CALLS = tuple(N * (3 if i < 34 else len(FIXED) + 2 + 2 * (i - 34)) for i in range(40))
LETTERS = "ABCDU"
PLAN = {
    "prev": lab_plan.digest(prev.PLAN),
    "artifact": bundle.SHA,
    "rows": ROWS,
    "tasks": TASKS,
    "arms": ARMS,
    "calls": CALLS,
    "seed": SEED,
    "draws": DRAWS,
    "family": FAMILY,
    "letters": LETTERS,
    "757": "192 disjoint new stems. Same six positions in Korean and English. Confirm U absent, U first, U last. A first and A last as positive and distractor controls. Reapply archived direction only, fixed plus sign. Exact BF16 replay, rolled batch and undo checks.",
    "758": "Primary KO: any previously correct item across the first three roles lost to a unique A per stem. Mean > negative, rotated, swapped-position, only59, and English mean (same stems). Separate 60 alone > minus60, orth60, only59. Require positive paired mean in each 96 and exact paired sign p<.025/32 for each contrast. Descriptive per-role and dose counts. Report all losses including ties.",
    "759": "For each language and role independently measure A minus mean(B,C,D) and A minus correct (omit Afirst). Require mean increase over native, negative, rotation, swap and only59; only60 above native, minus60, orth60 and only59. Test 60-only recovery of the mean above half, 59 below half, 60 greater. All role statements require both metrics where defined.",
    "760": "Trace only60 via last vs complementary prefix at layer entrances 35 to 39. R=1-SSE(cut,only60)/SSE(native,only60). A route dominates when R>.5, complement below half and better than complement across both metrics. Test both directions. Report actual matched A losses separately. Require per-row strict wins >=80/96 and >=17/24 with positive average margin every quarter. Sign tests exclude zeros, both block means positive, p<.025/4096. Conditional stratified paired intervals. Score recovery cannot establish identity of a path into unembedding.",
}


def panels(s):
    return (*prev.panels(s), "A" + s[1:], s[:-1] + "A")


@lru_cache(maxsize=1)
def archive():
    item = prev.prev
    extra = []
    for _ in range(11):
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

    exclude.update(frozenset(w) for s in prev.stems() for w in prev.panels(s))

    return ref.reserve, extra, exclude


@lru_cache(maxsize=1)
def stems():
    reserve, extra, exclude = archive()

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
    enc = prev.p.diction.prev.templates.task.encode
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
        parent == json.loads((ROOT / "pivot-portage-inputs.json").read_bytes()), "prior"
    )
    return {
        "index": parent["index"],
        "previous": lab_plan.digest(parent),
        "plan": lab_plan.digest(PLAN),
        "pairs": lab_plan.digest(stems()),
    }


if __name__ == "__main__":
    body = json.dumps(spec(), indent=2)
    with (ROOT / "pivot-alphashift-inputs.json").open("x") as f:
        print(body, file=f)
