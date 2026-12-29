"""Validate both 214/215 tasks without treating repeated questions as new observations."""

import json
import sys
from pathlib import Path

import numpy as np

from experiments.cale import preflight
from experiments.cale import single_plan as p
from experiments.cale import spacing_data as shared
from experiments.cale.causal_stats import check

SHAPE = (96, len(p.FORMS), 2, 2, 2)
FAIL = (96, 4, 4, 2)
verify_scores = shared.verify_scores


def reference(root, seed):
    return shared.reference(root, seed, spec=p, size=16 * p.ROWS)


def select(rows, role):
    check(role in ("failure", "path"), "task")
    return np.array([j for j, r in enumerate(rows) if r["role"] == role])


def labels(rows):
    return np.asarray([r["prompt_gold"] for r in rows]).reshape(SHAPE)


def diagnostic(z, y):
    check(
        y.shape == FAIL
        and np.all(y[..., 0] == np.array([3, 3, 3, 2]))
        and np.all(y[..., 1] == np.array([1, 0, 2, 1])),
        "wrong diagnostic order",
    )
    perf = shared.strength(z, y)
    tests = {}
    for metric in ("margin", "choice"):
        v = perf[metric][..., 0]
        tests["baseline." + metric] = v[:, 0, 0]
        drop = v[:, 0] - v[:, 3]
        for j, order in enumerate(p.PAIRS[1:], start=1):
            tests[f"selectivity.{metric}.{order}"] = drop[:, 0] - drop[:, j]
        for m in range(3):
            tests[f"selectivity.{metric}.better{m}"] = v[:, m, 0] - v[:, 3, 0]
        tests["interaction." + metric] = (
            v[:, 1, 0] + v[:, 2, 0] - v[:, 0, 0] - v[:, 3, 0]
        )
    wins = perf["win"]
    b = (wins[:, 3, 0, 0] == 1).astype(float)
    tests["destination.more_B"] = b - (wins[:, 0, 0, 0] == 1)
    for i in (0, 2):
        tests["destination.over_" + "ABC"[i]] = b - (wins[:, 3, 0, 0] == i)
    stats = shared.tests(tests)
    ok = {
        prefix: all(v["pass"] for k, v in stats.items() if k.startswith(prefix + "."))
        for prefix in ("baseline", "selectivity", "interaction", "destination")
    }
    ok["baseline"] &= int((wins[:, 0, 0, 0] == 3).sum()) >= 72
    groups = {}
    for j, pair in enumerate(p.PAIRS):
        for flip in (0, 1):
            rows = []
            for mask in range(4):
                indices = np.s_[:, mask, j, flip]
                a = wins[indices]
                correct = a == y[indices]
                old = wins[:, 0, j, flip] == y[:, 0, j, flip]
                rows.append(
                    {
                        "right": int(correct.sum()),
                        "correct_to_wrong": int((old & ~correct).sum()),
                        "wrong_to_correct": int((~old & correct).sum()),
                        "counts": np.bincount(a, minlength=5).tolist(),
                        "margin": round(float(perf["margin"][indices].mean()), 9),
                    }
                )
            groups[pair[::-1] if flip else pair] = rows
    switch = (wins[:, 0, 0, 0] == 3) & (wins[:, 3, 0, 0] == 1)
    both = (wins[:, 1, 0, 0] == 3) & (wins[:, 2, 0, 0] == 3)
    return {
        "conditions": groups,
        "d_to_b": int(switch.sum()),
        "d_to_b_singles_still_d": int((switch & both).sum()),
        "tests": stats,
        "verdict": {k: v and ok["baseline"] for k, v in ok.items()},
    }


def cohort(root, group):
    a, b = [reference(root, s) for s in p.COHORTS[group]]
    rows = a[0] + b[0]
    z = np.concatenate([a[1], b[1]])
    y = np.array([r["prompt_gold"] for r in rows])
    main = select(rows, "path")
    diag = select(rows, "failure")
    check(len(main) == 3840 and len(diag) == 3072, "bad groups")
    saved = shared.grade(z[main].reshape(*SHAPE, 4), y[main].reshape(SHAPE), p.FORMS)
    fault = diagnostic(z[diag].reshape(*FAIL, 4), y[diag].reshape(FAIL))
    # Same prompts can occur in both tasks. Quantify agreement, never add their denominators.
    seen = {}
    repeats = 0
    differ = 0
    for i, r in enumerate(rows):
        key = (r["question"], r["letters"], tuple(r["options"]), r["mask"])
        if key in seen:
            check(
                rows[seen[key]]["role"] != r["role"], "unplanned within-task duplicate"
            )
            repeats += 1
            differ += int(not np.array_equal(z[i], z[seen[key]]))
        seen[key] = i
    return saved | {
        "references": a[2] + b[2],
        "diagnostic": fault,
        "repeated": repeats,
        "different_scores_on_repeats": differ,
    }


def native(root=p.ROOT):
    check(p.unique() == 9360, "overlap")
    return {g: cohort(root, g) for g in p.COHORTS}


def gate(root):
    saved = preflight.read(root / "single-native.json")
    check(set(saved) == set(p.COHORTS), "cohorts")
    for g in p.COHORTS:
        fresh = cohort(root, g)
        check(fresh == saved[g] and fresh["pass"], "path native gate")
    return saved


def identity(rows, ref, job):
    return shared.identity([r for r in rows if r["role"] == "path"], ref, job)


def audit(logs):
    return shared.audit(logs, expected_count=80)


def half(root, seed):
    rows, base, refs = reference(root, seed)
    indices = select(rows, "path")
    filtered = [rows[i] for i in indices]
    check(len(indices) == 1920, "incorrect path count")
    return shared.assemble(
        root / p.SEEDS[seed], filtered, base[indices], refs, "single", identity, audit
    )


if __name__ == "__main__":
    print(
        json.dumps(
            native(Path(sys.argv[1]) if len(sys.argv) > 1 else p.ROOT),
            indent=2,
            allow_nan=False,
        )
    )
