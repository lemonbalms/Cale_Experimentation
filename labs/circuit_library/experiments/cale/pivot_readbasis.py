"""Test a frozen two-head direction learned from a disjoint prior prompt batch."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_lagflow as prev
from experiments.cale.causal_stats import check

prior = prev.prev
w = prior.w
ROOT, bundle, LETTERS, panels = prior.ROOT, prior.bundle, prior.LETTERS, prior.panels
SEED, DRAWS, FAMILY = 778791, 10000, 65536
TASKS = {
    **prior.TASKS,
    "ko2": "목록에서 맨 앞의 글자를 찾으세요. 대문자 하나만 답하세요.",
}
ROWS = (("anchor", "absent"), *prior.ROWS, *(("ko2", r) for _, r in prior.ROWS[:5]))
N = len(ROWS)
PAIRS = tuple(prior.PAIRS)
# All high-prefix interventions share 48: high 38 input at 63, high prefix at 39.
CROSS = tuple(
    f"{mode}.{k}.1" for mode in ("only", "rest", "mean", "remove") for k in PAIRS
)
EXTRA = (
    "only.h2.1",
    "only.h3.1",
    "only.p2.0",
    "rest.p2.0",
    "meanrot.1",
    "project.1",
    "perp.1",
    "removeproj.1",
    "swapdelta.1",
    "undo.1",
)
DROP = tuple(f"drop.{k}.{s}" for k in PAIRS for s in (0, 1))
ARMS = ("native", "m0", "m48", "m63", *CROSS, *EXTRA, *DROP)
# Three projected captures, two endpoint replays, each intervention and the
# unmodified/rolled/restored layer. Anchor is never included in estimates.
CALLS = tuple(
    N
    * (
        3
        if i < 34
        else 4
        if i < 38
        else 8 + len(ARMS) - 4
        if i == 38
        else 3 + len(ARMS) - 1
    )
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
    "tasks": TASKS,
    "anchor": "781 shard 0 row 0",
    "artifact": bundle.SHA,
    "791": "Three identical extractions from the first Korean absent batch of 781, 64 prompts not used in evaluation. At layer 38 and fixed shifted final input, take the mean difference in the prefix-dependent projection input at 63 for each pair. Save as FP32 and reload for use on 192 fresh stems in KO, EN and KO2. No adjustment with evaluation data. Check anchor native and shifted scores vs the stored run, archive identity, two endpoint replays, strict isolation and undo.",
    "792": "Revalidate on A-absent, U first and U last. Score A versus mean BCD and A versus gold. Compare low-prefix replacement of only heads 2,3 under high context (rest.p2.1) against removal of their entire outputs, with 15 equal-size alternatives. Count full-vocabulary native losses, true recoveries, new errors and ties; strict A removal is not recovery unless the gold wins. For specific behavior require at least one original A loss, every affected item recovered and no new failures; require no native loss from full deletion. Compare gold rescues per distinct stem against all controls.",
    "793": "Prespecified additive prediction of the A minus gold margin under the full shift: on the 48 background add the separate increments from head 2, head 3 and the remaining 30. Also test each pair and rest. Count hits, extras and misses among original winners using >0; exact needs nonempty positives and no discrepancies in any of the three roles combined. Retain ties and full-vocabulary outcomes separately. Repeat the 2..6 initial margins as synthetic diagnostics. No access to joint outcomes for predictions.",
    "794": "Against the effect of only.p2.1 relative to m48, assess adding the archived constant pair, the item-specific component parallel to it, its orthogonal complement, a 90-degree equal-norm rotation of the mean, and displacement swapped between heads. Also subtract the fixed mean or the projection from the full top endpoint and compare to rest.p2.1. R>.5 and better than rotation for a fixed forward representation, parallel R>.5, perpendicular R<.5 and lead for the direction. Reverse R>.5 separately. Rank all 16 pairs on reduction of residual error to m63 from m48 using own archived means. Require superiority to every same-width alternative for selectivity. Compare whole-output deletion and reverting just the change against the same m63 vs native reference. Check individual native and changed predictions separately.",
    "795": "192 independent stems. Both 96 block means positive and one-sided nonzero exact paired p<.025/65536, 10000 resamples within blocks. Require original eligibility as in 781 for each role. Require every one of six score cells per prompt. Language, role, actual choices, synthetic readouts and scores separate. Report failures on frozen prompt variants. Afirst and Alast diagnostic. Any common claim requires replication on KO2 as well as KO; assess English separately. Claim no task representation from a normalized score alone.",
}


def used():
    reserve, extra, exclude = prev.used()
    exclude.update(
        frozenset(q)
        for s in prev.stems()
        for c in (0, 2)
        for q in prev.w.diction.prev.variants(s)[c]
    )
    return reserve, extra, exclude


@lru_cache(maxsize=1)
def stems():
    reserve, extra, exclude = used()

    def fresh(s):
        if set(s).intersection(LETTERS) or any(
            frozenset(q) in exclude for q in panels(s)
        ):
            return ()
        return (panels(s),)

    return reserve.reserve(SEED, extra, layouts=fresh, expected=5)


def words(job, n):
    if n == 0:
        return prior.words(0, 0)
    return [panels(s)[(n - 1) % 5] for s in stems()[job::3]]


def labels(job, n):
    return [[ord(w[i]) - 33 for i in (0, 1, 5)] for w in words(job, n)]


def encode(tok, job):
    check(job in range(3), "job")
    enc = w.original.prev.p.diction.prev.templates.task.encode
    seq = []
    for n, (lang, role) in enumerate(ROWS):
        batch = []
        for word in words(job, n):
            v = enc(
                tok, word, ((TASKS["ko" if lang == "anchor" else lang], ("", "")),)
            )[0]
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
        parent == json.loads((ROOT / "pivot-lagflow-inputs.json").read_bytes()),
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
    with (ROOT / "pivot-readbasis-inputs.json").open("x") as f:
        print(body, file=f)
