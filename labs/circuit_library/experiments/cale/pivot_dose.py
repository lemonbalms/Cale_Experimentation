"""Post hoc dose trajectories on 280 and 281. No new or confirmatory observations."""

import json
from collections import Counter

import numpy as np

from experiments.cale import pivot_message_report as report
from experiments.cale.causal_stats import check

p = report.p
LEVELS = ("post19", "half", "fixed", "extra", "double")


def summarize(x, angles, t):
    coef = np.asarray(angles, float)[:, t, 2]
    check(coef.shape == (96,) and np.isfinite(coef).all(), "coefficient")

    def dose(field):
        return np.column_stack([x[k][field][:, t] for k in LEVELS])

    hit = dose("other")
    margin = dose("target_gap")
    check(np.array_equal(hit, margin > 0), "strict decision")
    rows = ["".join(map(str, row)) for row in hit.tolist()]
    mono = (np.diff(hit, axis=1) >= 0).all(1)
    gaps = (np.diff(margin, axis=1) >= 0).all(1)
    switched = x["parallel"]["other"][:, t] - hit[:, 2]
    relationship = switched * (coef - 1)

    def count(z):
        return int(z.sum())

    return {
        "strict_patterns": dict(sorted(Counter(rows).items())),
        "no_strict_reversal": count(mono),
        "nondecreasing_gap": count(gaps),
        "nondecreasing_gap_and_change": count(
            gaps & (hit[:, 0] == 0) & (hit[:, -1] == 1)
        ),
        "no_reversal_and_change": count(mono & (hit[:, 0] == 0) & (hit[:, -1] == 1)),
        "reversals_one_based": (np.flatnonzero(~mono) + 1).tolist(),
        "different_parallel_vs_unit": count(switched != 0),
        "larger_coefficient_wins": count(relationship > 0),
        "smaller_coefficient_wins": count(relationship < 0),
        "coefficient_range": [float(coef.min()), float(coef.max())],
    }


def main(root=p.ROOT):
    data, hashes, _ = report.load(root)
    ref = p.preflight.read(root / "pivot-message.json")
    check(
        hashes == ref["hashes"] and ref["plan"] == p.lab_plan.digest(p.PLAN), "scores"
    )
    a = [None] * 384
    for j in range(3):
        obj = p.preflight.read(root / "pivot-280" / f"message-{j}.json")
        a[j::3] = [d["alignment"] for d in obj["angles"]]
    records = {}
    for i, group in enumerate(p.GROUPS):
        records[group] = {}
        for j, l in enumerate("AB"):
            begin = 192 * i + 96 * j
            x = data[group][l][0]
            records[group][l] = [
                summarize(x, a[begin : begin + 96], t) for t in range(2)
            ]
    return {
        "scope": "Post hoc. Existing scores on 100 background with E present, never clean. Sorted dose coefficients 0, 0.5, 1, 1.5 and 2. No reversal includes unchanged cases. No new hypothesis tests.",
        "levels": list(LEVELS),
        "hashes": hashes,
        "rows": records,
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
