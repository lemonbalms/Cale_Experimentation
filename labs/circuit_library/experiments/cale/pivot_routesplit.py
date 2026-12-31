"""Separate routing from expert computation and test real head-pair weights."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_entrysplit as prev
from experiments.cale.causal_stats import check

prior = prev.prev
ROOT, bundle, LETTERS, panels, TASKS, w = (
    prior.ROOT,
    prior.bundle,
    prior.LETTERS,
    prior.panels,
    prior.TASKS,
    prior.w,
)
SEED, DRAWS, FAMILY = 778811, 10000, 65536
COHORTS = 4
PRIMARY = tuple(
    (lang, role)
    for lang in ("ko", "ko2", "en")
    for role in ("absent", "Ufirst", "Ulast")
)
CHECKS = tuple(
    (lang, role) for lang in ("ko", "ko2", "en") for role in ("Afirst", "Alast")
)
ROWS = (("anchor", "absent"), *(PRIMARY * COHORTS), *CHECKS)
N = len(ROWS)
RULES = {k: prior.RULES[k] for k in ("heads", "second")}
BASE = ("1", "3", "5", "7", "9", "11", "13", "15", "h2", "h3", "8", "undo")
PAIRS = tuple(prior.prior.PAIRS)
STAGES = ("pre", "mix", "expert", "mlp", "inject", "exit")
ROUTES = ("fixed", "ids", "weights", "mix1", "fixed1")
LESIONS = tuple(f"{s}.{k}" for s in ("clean", "high") for k in PAIRS)
ARMS = (
    "native",
    "clean",
    *BASE,
    *LESIONS,
    "reinstall",
    *(f"{rule}.{s}" for rule in RULES for s in STAGES + ROUTES),
)
# Three endpoint captures, basic reads, two real-weight series,
# explicit reload, two boundaries per rule plus one restoration replay.
CALLS = tuple(
    N
    * (
        3
        if i < 34
        else 4
        if i < 38
        else 3 + 3 + len(BASE) + len(LESIONS) + 1 + 2 * len(RULES) + 1
        if i == 38
        else 3 + len(ARMS) - 1
    )
    for i in range(40)
)
PLAN = {
    "seed": SEED,
    "previous": lab_plan.digest(prev.PLAN),
    "rows": ROWS,
    "rules": RULES,
    "arms": ARMS,
    "calls": CALLS,
    "artifact": bundle.SHA,
    "family": FAMILY,
    "draws": DRAWS,
    "811": "Four disjoint cohorts of 192 stems, roles without A and two controls with A in cohort 1. Same Korean, Korean paraphrase, English and held-out 64 anchor as 801. Shift 34.60. Hold the high last input to 38 and preceding states at 39. Reproduce the 801 heads and second-order expressions on partial states, excluding 15. Check prior anchor, permutation, no-op, exact replays, and exact reinstalls.",
    "812": "Measure additive reconstructions before MLP mixing, then after recombining mixed input/residual/gain, routed plus shared outputs separately, total MLP, injection product, and layer exit. Use FP64 sums and cast once per field. At each site execute downstream operations on that joint state. Compare every earlier adjacent stage vs later, and pre vs exit, squared errors to 15 on A-gold and A-BCD. Check R>.5 relative to 1. A smaller score error does not imply identical winners.",
    "813": "To test router effects, change only the routed output in the expert reconstruction. Recompute each partial input with the combined mixed input's eight ids and weights (fixed), its ids alone or rank weights alone. Compare each against unmodified expert reconstruction with mix as target, fixed vs either partial clamp, and fixed vs expert with 15 as target. Repeat the joint clamp using 1's router and compare squared error vs mix1 against the original expert vs mix error. Separate set changes from rank and weight changes. Exact restoration of every factual routed output, same BF16 tiles. No claim from route-frequency changes alone.",
    "814": "Physically delete 256 adjacent projection columns at 38 on the final row only under native and shifted inputs, pairs (0,1) through (30,31). Check equivalence to zeroing corresponding inputs. Reload 2/3 from disk and replay both states. Require D=1-SSE(edited shift)/SSE(original shift)>.5 and lead over all other pairs, assess original qualification and at most one lost clean win per 96-set block per role. Report strict A rescues, new lost wins, and ties per pair. Compare number restored by 2/3 against each matched deletion by paired signs per stem. Assess the A controls separately.",
    "815": "One-sided non-tied exact paired signs, p<.025/65536 with all eight block means positive, stratified paired 10000 resamples for R and D. As in 801, original eligibility per role requires >=80 wins per 96 and >=17 wins and positive mean margin per 24. Require all six cells per language and both Korean prompts to replicate. Choice tests pool roles per stem. Exact A reproduction needs positive cases and zero extras or misses. Keep membership and last-mile arithmetic descriptive. Parameter dependence alone is not isolated storage.",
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
        parent == json.loads((ROOT / "pivot-entrysplit-inputs.json").read_bytes()),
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
    with (ROOT / "pivot-routesplit-inputs.json").open("x") as f:
        print(body, file=f)
