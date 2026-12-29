"""Out-of-list, cross-language test of low-dimensional directions at a fixed causal cut."""

import numpy as np

from experiments.cale import causal_order as order
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

NAME = "list-space-5"
SEED = 280041
TARGETS = ("english", "korean", "left")
RANKS = (1, 4, 16)
ARMS = (
    "base",
    "whole",
    "mean",
    "noise",
    "id_mean",
    "r1",
    "r4",
    "r16",
    "rest1",
    "rest4",
    "rest16",
    "noise1",
    "noise4",
    "noise16",
    "noop",
)
RULES = {
    "revision": preflight.REVISION,
    "seed": SEED,
    "arms": list(ARMS),
    "train": "24 distinct English lists, rightmost vs second from right, average both record IDs. No scores or labels in the basis. Uncentered SVD of causal differences, plus mean and nuisance record-ID direction.",
    "test": "48 new lists in English, Korean and English counting 4 vs 3 from left. Same underlying pair of values. Each list is used once per condition and direction, order of answer letters balanced.",
    "cut": "After layer 19, 14 positions from first digit to last digit of list incl separators. Add signed training mean (no test donor); controls are same-length random signs and equal-norm mean record change. Projected arms use a paired donor. Joint branches to final layer.",
    "primary": "Training mean: require both directions and panels positive for raw effect, whole-swap and native separation, plus lower 95% bound >0 vs absolute random and absolute ID shifts (separately). Both remaining directions must transfer to call it language and numeral independent.",
    "rank": "For ranks 1,4,16: compare within-pair projection vs same-norm random sign, residual vs zero, and whole minus residual. Evidence of a compact subspace requires >=50% of mean whole effect in both panels, positive lower CI for projection minus absolute control and for whole minus residual. Report all ranks as exploratory.",
    "uncertainty": "10000 paired bootstrap draws on lists stratified by form; no correction for multiple exploratory contrasts.",
}


def datasets(seed=SEED):
    used = {tuple(sorted(r["options"])) for r in order.items()}
    train = [
        r
        for r in order.items(seed)
        if r["order"] == "after" and r["lang"] == "en" and r["panel"] == 0
    ]
    base = [r for r in order.items(seed + 1) if r["order"] == "after" and r["u"] == 1]
    tests = {
        "english": [r for r in base if r["lang"] == "en"],
        "korean": [r for r in base if r["lang"] == "ko"],
    }
    tests["left"] = []
    for r in tests["english"]:
        k = 5 - r["k"]
        query = (
            f"Select item {k} counting from the left, with the first as 1."
            if not r["panel"]
            else f"Find number {k} from the start, counting the initial entry as 1."
        )
        q = f"Record ID 1.\n{query}\nList: {r['list']}"
        tests["left"].append({**r, "question": q})
    trainkeys = {tuple(sorted(r["options"])) for r in train}
    testkeys = {tuple(sorted(r["options"])) for r in base}
    check(
        len(trainkeys) == 24
        and len(testkeys) == 48
        and not trainkeys & testkeys
        and not (trainkeys | testkeys) & used,
        "overlap",
    )
    return train, tests


def contract():
    train, tests = datasets()
    return RULES | {
        "training": lab_plan.digest(train),
        "targets": {g: lab_plan.digest(rows) for g, rows in tests.items()},
    }


def basis(examples):
    """Return normalized principal directions without centering away the mean contrast."""
    x = np.asarray(examples, dtype=np.float64)
    check(
        x.ndim == 2 and min(x.shape) >= max(RANKS) and np.isfinite(x).all(),
        "invalid activations",
    )
    vals, u = np.linalg.eigh(x @ x.T)
    use = np.arange(len(vals) - 1, len(vals) - max(RANKS) - 1, -1)
    check(vals[use].min() > 1.0e-10 * vals.max(), "insufficient rank")
    v = (u[:, use].T @ x) / np.sqrt(vals[use, None])
    check(np.allclose(v @ v.T, np.eye(len(v)), atol=1e-6), "bad directions")
    return v.astype(np.float32), [
        float(vals[use[:k]].sum() / vals.sum()) for k in RANKS
    ]


def span(seq, changed):
    check(len(seq) == len(changed), "token count changed")
    positions = [i for i, (a, b) in enumerate(zip(seq, changed, strict=True)) if a != b]
    check(len(positions) == 8 and positions[-1] - positions[0] == 13, "list token span")
    return positions[0]


WIDE_SEED = 280043
WIDE_NAME = "query-space-6"


def wide_contract():
    old_train, old_test = datasets()
    train, tests = datasets(WIDE_SEED)
    old = {tuple(sorted(r["options"])) for r in old_train + old_test["english"]}
    check(
        not any(tuple(sorted(r["options"])) in old for r in train + tests["english"]),
        "previous list overlap",
    )
    return RULES | {
        "seed": WIDE_SEED,
        "training": lab_plan.digest(train),
        "targets": {g: lab_plan.digest(rows) for g, rows in tests.items()},
        "cut": "After layer 19, 34 positions immediately preceding the first answer option value. Excludes the input digit. Learned mean, matched random signs, report-number control, paired projections. All arms kept together through final layer.",
        "scope": "New lists for an independent test in the larger region; compare rank effects descriptively. All forms required for a shared signal.",
    }
