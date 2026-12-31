"""Trace additive head cuts and rank substitutions on two non-overlapping panels."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_arrival as prev
from experiments.cale import pivot_routeatom as old
from experiments.cale.causal_stats import check

ROOT, LETTERS = old.ROOT, old.LETTERS
SEED, DRAWS, FAMILY = 778826, 10000, 4096
PRIMARY = old.PRIMARY
ROWS = PRIMARY * 4
N = len(ROWS)
CUTS = ("15", "high.h2", "high.h3", "high.p2")
SITES = ("projection", "att38", "mix38", "exit38", "att39", "exit39", "mixer")
EXPERT = ("heads.weights", "member", "term", "sumExit")
# The last 32 are individual rank substitutions at the actual input.
ARMS = ("native", *CUTS, *SITES, *EXPERT, *("one." + k for k in old.SLOTS))
COMPARE = tuple(zip(SITES, (*SITES[1:], "logits"), strict=True))
SHIFT = (("term", "sumExit"), ("sumExit", "sumScore"), ("term", "sumScore"))
# At 38: ordinary, roll, undo; high projection; four cuts; three additive replays;
# true-state reinsertion; source read and four head terms plus their mixed state.
CALLS = tuple(
    N
    * (
        3
        + int(34 <= i < 38)
        + 15 * int(i == 38)
        + (4 + 4 + 2 + 1 + len(EXPERT) + len(old.SLOTS)) * int(i == 39)
    )
    for i in range(40)
)
PLAN = {
    "previous": lab_plan.digest(prev.PLAN),
    "seed": SEED,
    "rows": ROWS,
    "arms": ARMS,
    "comparisons": COMPARE,
    "substitutions": SHIFT,
    "calls": CALLS,
    "draws": DRAWS,
    "family": FAMILY,
    "artifact": old.bundle.SHA,
    "826": "Retrospective replay of all 6912 primary inputs of 816, then disjoint prospective replication of equal size. Exclude the anchor and A-present controls. Same intervention at layer 34 position 60. Require exact retrospective identity of native, the four joint/single/uncut endpoints, weights baseline, full membership and all 32 single substitutions. No selection on prospective errors.",
    "827": "Remove 2, 3, or both at 38 last read; keep every other projected input fixed. Add the singles and subtract the uncut state in FP64 and cast once. Replay the full remaining model after each of projection, attention residual, mixed triple, 38 exit, 39 attention residual, 39 exit or final mixer. Check zero interaction at projection input, check true joint reinsertion, record relative and absolute differences at each site. Logit-level prediction uses the entire vocabulary without a final cast. Score joint-only rescues, ties and all false positives. Small selected groups are descriptive.",
    "828": "Read gold and A by FP64 dot products from the same last states and weight rows. Decompose the signed joint-cut residual into consecutive differences of counterfactual gaps ending at the additive logits and a last precision term. Require telescoping per row. Compare squared margin errors at all ordered neighboring sites in both directions, separately for ordinary and paired FP64 gaps. No equivalence of a changed prediction error with a uniquely nonlinear unit.",
    "829": "Freeze the heads recipe and shared expert, gain and weights at mixed ranks. Match incoming to outgoing IDs in rank order. For each of four terms, sum all 8 individual changes in the actual routed output before merging the four terms (term). Compare with summation of 32 individual exit changes (sumExit), and of 32 final score changes (sumScore). Compare against full membership replay on cases with >=2 changes. Require term vs sumScore and term vs sumExit reductions in all roles of both Korean prompts. Report 8th rank changes in multiple terms separately. No inference for singleton identities or sparse subsets.",
    "830": "Use only prospective sets for tests. For each language separately, require all three roles and both readout precisions. Paired nonzero one-sided signs per unordered list at .025/4096, means positive in both halves and nonnegative in each quarter. Require at least 10 multi-change events per 192-set quarter for conditional tests. 10000 paired resamples within 96-set blocks. Native eligibility >=80/96 and >=17/24 strict gold winners with positive mean gold margin per quarter. State when ties, discovery or eligibility limit conclusions.",
}


def used():
    reserve, extra, exclude = prev.used()
    exclude.update(
        frozenset(q) for s in prev.stems() for pair in prev.layouts(s) for q in pair
    )
    return reserve, extra, exclude


@lru_cache(maxsize=1)
def stems():
    reserve, extra, exclude = used()

    def fresh(s):
        panels = old.panels(s)
        if set(s).intersection(LETTERS) or any(frozenset(w) in exclude for w in panels):
            return ()
        return (panels,)

    result = []
    for j in range(4):
        batch = reserve.reserve(SEED + j, extra, layouts=fresh, expected=5)
        exclude.update(frozenset(q) for s in batch for q in old.panels(s))
        result.extend(batch)
    return result


def words(job, n, fresh):
    check(0 <= n < N and job in (0, 1, 2), "index")
    if not fresh:
        return old.words(job, n + 1)
    offset = 192 * (n // 9)
    return [old.panels(s)[n % 3] for s in stems()[offset + job : offset + 192 : 3]]


def labels(job, n, fresh):
    return [[ord(w[i]) - 33 for i in (0, 1, 5)] for w in words(job, n, fresh)]


def encode(tok, job, fresh):
    if not fresh:
        prior = old.encode(tok, job)
        check(
            lab_plan.digest(prior)
            == json.loads((ROOT / "pivot-routeatom-tokens.json").read_bytes())[job],
            "prior ids",
        )
        return prior[1:37]
    enc = old.w.original.prev.p.diction.prev.templates.task.encode
    panel = []
    for n, (lang, _) in enumerate(ROWS):
        row = []
        for w in words(job, n, True):
            v = enc(tok, w, ((old.TASKS[lang], ("", "")),))[0]
            check(len(v) == 64 and v[40:56:3] == [ord(c) - 33 for c in w], "layout")
            if panel:
                check(v[58:] == panel[0][0][58:], "suffix")
            row.append(v)
        check(len(row) == 64, "batch")
        panel.append(row)
    return panel


@lru_cache(maxsize=1)
def spec():
    prior = prev.spec()
    check(
        prior == json.loads((ROOT / "pivot-arrival-inputs.json").read_bytes()), "prior"
    )
    return {
        "index": prior["index"],
        "previous": lab_plan.digest(prior),
        "plan": lab_plan.digest(PLAN),
        "pairs": lab_plan.digest(stems()),
    }


if __name__ == "__main__":
    body = json.dumps(spec(), indent=2)
    with (ROOT / "pivot-pairgap-inputs.json").open("x") as f:
        print(body, file=f)
