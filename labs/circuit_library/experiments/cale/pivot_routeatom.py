"""Preregister repeated choice prediction, single-head lesions and individual route edits."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_routesplit as prev
from experiments.cale.causal_stats import check

prior = prev
ROOT, bundle, LETTERS, panels, TASKS, w = (
    prior.ROOT,
    prior.bundle,
    prior.LETTERS,
    prior.panels,
    prior.TASKS,
    prior.w,
)
SEED, DRAWS, FAMILY = 778816, 10000, 65536
COHORTS, PRIMARY, CHECKS, ROWS, N = (
    prev.COHORTS,
    prev.PRIMARY,
    prev.CHECKS,
    prev.ROWS,
    prev.N,
)
RULES, BASE, STAGES, ROUTES, PAIRS = (
    prev.RULES,
    prev.BASE,
    prev.STAGES,
    prev.ROUTES,
    prev.PAIRS,
)
TERMS = tuple(RULES["heads"])
SLOTS = tuple(f"{k}.{j}" for k in TERMS for j in range(8))
SINGLES = tuple(f"{side}.h{n}" for side in ("clean", "high") for n in (2, 3))
LESIONS = prev.LESIONS + SINGLES
FACTORS = ("member", "order", "altMember", "altOrder", "restored")
LOCAL = tuple(f"{key}.{slot}" for key in ("one", "omit") for slot in SLOTS)
ARMS = prev.ARMS + SINGLES + FACTORS + LOCAL
CALLS = (*prev.CALLS[:38], prev.CALLS[38] + N * len(SINGLES), N * (len(ARMS) + 2))
PREDICT = ("second.mix", "second.mix1", "heads.mix1")
PLAN = {
    "seed": SEED,
    "previous": lab_plan.digest(prev.PLAN),
    "draws": DRAWS,
    "family": FAMILY,
    "rows": ROWS,
    "rules": RULES,
    "arms": ARMS,
    "calls": CALLS,
    "artifact": bundle.SHA,
    "predictions": PREDICT,
    "816": "Four fresh cohorts of 192 disjoint sets. Keep 811 prompts, three absent-A roles per language and first-cohort A controls. Freeze second.mix as primary, second.mix1 and heads.mix1 as controls. Original strict wins only for event recovery. Require positive strict A switches with zero extras and omissions in both Korean prompts. Separately require no top-identity or tie-status differences, report whole panel as well. No inference for an empty event set. Check prior 64 anchor across all 69 shared arms, source weights, ids, routes, restoration and permutation.",
    "817": "At layer 38 position 63 delete the actual 128 columns for head 2 or 3 separately in native and shifted conditions. Repeat the 256-column pair with all other pairs. Compare squared shift suppression D>.5, pair vs each single and each other pair, both directions between singles. Record eligibility and at most one original loss per block per role. Count the same induced A errors rescued by both, by each alone, neither but by pair, and lost rescues. Test rescue differences per stem vs both singles and all other pairs. Verify reinstallation.",
    "818": "For the heads formula hold weights at mixed ranks in every partial. Match old-only to new-only expert ids by rank. Member keeps shared ids at source ranks, order places source ids at the target ranks of their matches. Compare member vs weights, fixed vs order, member vs order, order vs weights, fixed vs member and fixed vs weights on squared errors to heads.mix. Repeat with reversed pairing. Compare full prediction vs 15 separately. Require all six cells under both Korean prompts. Local error is not behavioral mediation.",
    "819": "For every term and source rank substitute only its matched replacement, then omit only it from the full membership change. Keep eight distinct ids. Replay original routing. For rows with at least two changed slots evaluate additive predictions of membership effect from all single edits and all leave-one-out differences. Test error below half of unchanged squared error in both directions. Record missing support, per-slot counts, changed winners, score errors and selection ties. No claim from singly changed slots or zero effect.",
    "820": "Same original eligibility per role as 811. Exact paired nonzero signs by list with positive means in all eight 96-set blocks, p<.025/65536. Sparser conditional tests require at least 10 nonzero target effects in every block. 10000 within-block bootstrap resamples on full panels. Separately report descriptive conditional rates, raw winners and column perturbations. A conditional reconstruction needs the partial executions. Keep the A controls outside primary analyses.",
}


def used():
    reserve, extra, exclude = prev.used()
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

    result = []
    for i in range(COHORTS):
        batch = reserve.reserve(SEED + i, extra, layouts=fresh, expected=5)
        result.extend(batch)
        exclude.update(frozenset(q) for s in batch for q in panels(s))
    return result


def words(job, n):
    if n == 0:
        return prior.words(0, 0)
    offset = 192 * ((n - 1) // 9) if n <= len(PRIMARY) * COHORTS else 0
    role = ("absent", "Ufirst", "Ulast", "Afirst", "Alast").index(ROWS[n][1])
    return [panels(s)[role] for s in stems()[offset + job : offset + 192 : 3]]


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
        parent == json.loads((ROOT / "pivot-routesplit-inputs.json").read_bytes()),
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
    with (ROOT / "pivot-routeatom-inputs.json").open("x") as f:
        print(body, file=f)
