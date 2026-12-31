"""Cross head pairs at the last layer-38 read; separately match pre-edit margins."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_readsplit as prev
from experiments.cale.causal_stats import check

w = prev.w
ROOT, bundle, ROWS, N, LETTERS, TASKS, panels = (
    w.ROOT,
    w.bundle,
    w.ROWS,
    w.N,
    w.LETTERS,
    w.TASKS,
    w.panels,
)
SEED, DRAWS, FAMILY = 778781, 10000, 65536
PAIRS = {f"p{i}": (i, i + 2) for i in range(0, 32, 2)}
SETS = {**PAIRS, "h2": (2, 3), "h3": (3, 4), "group": (0, 8)}
EDIT = {**SETS, "swap": (2, 4)}
CROSS = tuple(f"{a}.{k}.{s}" for a in ("only", "rest") for k in SETS for s in (0, 1))
LESIONS = tuple(f"drop.{k}.{s}" for k in EDIT for s in (0, 1))
ARMS = ("native", "m0", "m15", "m48", "m63", *CROSS, *LESIONS)
# Per row at 38: clean, permutation and restoration, 4 prefix captures,
# 4 end checks, 4 per crossing, 2 each for physical edit, hook and restoration.
CALLS = (
    *w.CALLS[:38],
    N * (3 + 8 + len(CROSS) + 6 * len(EDIT)),
    N * (3 + len(ARMS) - 1),
)
GAPS = (2, 3, 4, 5, 6)
CALIPER = 0.125
PLAN = {
    "previous": lab_plan.digest(prev.PLAN),
    "seed": SEED,
    "draws": DRAWS,
    "family": FAMILY,
    "rows": ROWS,
    "arms": ARMS,
    "sets": EDIT,
    "calls": CALLS,
    "artifact": bundle.SHA,
    "caliper": CALIPER,
    "gaps": GAPS,
    "781": "Independent 192 stems. Reapply the 745 direction to position 60 only at 34. Repeat the 776 original accuracy, strict A loss comparison across languages, and 49 vs 14 test. Three primary absent-A roles, Korean primary and English assessed separately. Keep Afirst, Alast diagnostic. Exact behavioral transfer needs every new unique A loss among original wins with no extras and at least one such loss.",
    "782": "At fixed last input to 38, change prefix-dependent projection input only at 63. Cross each group and its complement both ways with remaining roads both native (0) or both shifted (1). Primary p2=(2,3) on 48 vs opposite on 0. Require R>.5, complement R<.5, R lead, improvement over 48, either single addition and all 15 other disjoint adjacent pairs. Report reciprocal omissions on 63, pair on 0, and nonadditivity between 2 and 3. No alternative primary selected.",
    "783": "Physically zero each set of projection columns, or exchange the two 128-column blocks of p2 with each other. Restore original slice, re-evaluate. Restrict effect to last row, verifying a separate projection-input edit gives bitwise identical spliced residual. For p2 restore from independent private BF16 file. Require D>.5, superiority over all matched zero lesions and both singles, eligible baseline and edited baseline with at most one lost native win per role. Describe choice rescues, new errors, energies and swap separately.",
    "784": "Match natural native gold-A gaps on common original winners per role and identical stem across prompts (within 1/8, also exact). Additionally match distinct or equal stems within role and block, sorted two-pointer without reuse within role, same caliper. Require at least 20 same-stem matches in each 96 block with both gaps <=4 for a low-gap comparison; report coverage and abstain when unmet. As a separate diagnostic, shift only the A readout by each item's native gold-A gap minus g, g=2..6. Apply identical bias across interventions per prompt; strict A requires beating every non-A, count ties. This synthetic readout aligns initial gaps, not hidden states. At g=4 test more shifted A wins on Korean than English on identical stems winning both originals. Other thresholds descriptive.",
    "785": "As in 776 use all six eligible absent-A cells for a common claim. Exact paired nonzero signs, both 96-block means positive, p<.025/65536, 10000 stratified paired resamples for R, D. Language contrasts on distinct stems, paired p<.025/8. Report joint effect minus both singles by signed mean, not proof of interaction. Scores, behavior and preserved accuracy are independent tests.",
}


def used():
    reserve, extra, exclude = prev.prev.used()
    exclude.update(
        frozenset(q)
        for s in prev.prev.stems()
        for c in (0, 2)
        for q in prev.prev.w.diction.prev.variants(s)[c]
    )
    exclude.update(frozenset(q) for s in prev.stems() for q in panels(s))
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
        parent == json.loads((ROOT / "pivot-readsplit-inputs.json").read_bytes()),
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
    with (ROOT / "pivot-readpair-inputs.json").open("x") as f:
        print(body, file=f)
