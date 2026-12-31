"""Test which downstream operation breaks additive prediction of the A choice."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_writebridge as prev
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
SEED, DRAWS, FAMILY = 778801, 10000, 65536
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
# Every predictive expression omits the full joint state 15.
RULES = {
    "pair": {"7": 1, "9": 1, "1": -1},
    "heads": {"h2": 1, "h3": 1, "9": 1, "1": -2},
    "single": {"3": 1, "5": 1, "9": 1, "1": -2},
    "second": {"7": 1, "11": 1, "13": 1, "3": -1, "5": -1, "9": -1, "1": 1},
    "third": {str(i): (-1) ** (1 + i.bit_count()) for i in range(15)},
}
SITES = ("proj", "att38", "exit38", "att39", "exit39", "mixer")
GRID = tuple(str(j) for j in range(16))
BASIC = (*GRID, "h2", "h3", "rot", "rotRest", "undo")
PRED = tuple(f"{stage}.{rule}" for stage in SITES for rule in RULES)
ARMS = ("native", "clean", *BASIC, *PRED)
# At 38 capture 3 reference states and each crossing. Verify joint
# replacements at both sites. At 39 replay those states and the exit sums.
CALLS = tuple(
    N
    * (
        3
        if i < 34
        else 4
        if i < 38
        else 3 + 3 + len(BASIC) + 2 * (len(RULES) + 1)
        if i == 38
        else 3 + 1 + len(BASIC) + 3 * len(RULES) + len(RULES) + 1
    )
    for i in range(40)
)
PLAN = {
    "previous": lab_plan.digest(prev.PLAN),
    "seed": SEED,
    "draws": DRAWS,
    "family": FAMILY,
    "rows": ROWS,
    "arms": ARMS,
    "calls": CALLS,
    "rules": RULES,
    "sites": SITES,
    "tasks": TASKS,
    "artifact": bundle.SHA,
    "801": "Four unseen cohorts of 192 six-letter lists. Same matched KO, KO2 and EN instructions, three roles with no A. Check A first or last separately in cohort one. Extract the 791 mean only on 64 old prompts and validate common arms. Keep 34.60 injection and background 48 fixed, cross original pair 2-3, fixed mean, residual and other heads at the final preprojection. Record true winners and ties separately. Rotate the fixed direction with and without the other heads. Independently verify disjoint token assignments, exact undo, native, high and permutation.",
    "802": "Predict the joint result 15 only from proper subsets. Pair and heads extrapolate two groups or three groups from state 1. Single adds mean, residual and remaining heads effects, second includes their pairwise interactions. Third excludes the four-way interaction including original read. Combine in FP64 and cast once to native dtype before downstream replay. Compare unrounded output contrasts separately. Reconstruction using an actual measured intermediate state is conditional and not a reusable predictor without those runs.",
    "803": "Measure the same rules after the 38 output projection, before 38 MLP hyper-connection, after 38, before 39 MLP hyper-connection, after 39, and after the final mixer before the head. At each reconstruction replay remaining model operations. Record per-input distances, exact-state and score matches. Verify true-state reinsertion at the three internal hooks and restoration. Compare adjacent stages by normalized squared output error. Local differences may reflect rounding as well as nonlinearity.",
    "804": "For A minus gold and A minus BCD mean, each role, both Korean instructions, English separately, test each rule and site (also final scores) for gain over half relative to no prefix read change (1); compare earlier vs later adjacent errors in both directions, pair vs heads, second vs single and third vs second. For the four read factors test 3 vs 1+rotation, 11 vs rotation with other 30, 11 vs 13, 7 vs 9 for lower squared error to 15. Also compare 3 vs rotation to target 7. Require all six cells on eligible original inputs to claim within-instruction effects; require KO and KO2 for replication.",
    "805": "Exact nonzero one-sided paired sign tests per stem, p<.025/65536, positive means in every 96-stem block, 10000 paired stratified resamples. Require >=80 wins per 96 and >=17 per 24, mean original gold lead positive per 24. Among original unique correct cases count unique A predictions, misses, extras and ties, full-choice disagreements, and A losses restored to unique gold after factor removal. Exact choice claim requires positives and no errors. Keep descriptive fitted logits, full head decisions and A controls separate. No learned parameters or selection on test outcomes.",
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
        parent == json.loads((ROOT / "pivot-writebridge-inputs.json").read_bytes()),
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
    with (ROOT / "pivot-readstage-inputs.json").open("x") as f:
        print(body, file=f)
