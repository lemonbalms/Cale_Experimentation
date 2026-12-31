"""Verify numerical replay separately from the predeclared estimator."""

import json

import numpy as np

from experiments.cale import pivot_lagflow as p
from experiments.cale import pivot_lagflow_verify as v
from experiments.cale.causal_stats import check

ARMS = (*p.BASE, *(f"m5.{arm}" for arm in p.BASE))


def collect(root, j):
    old, original = v.validate(root, j)
    data = (root / f"pivot-786-precision/chain-{j}.json").read_bytes()
    new = json.loads(data)
    check(
        all(
            old[k] == new[k]
            for k in (
                "prior",
                "weights",
                "source",
                "tokens",
                "job",
                "spec",
                "filters",
                "archive",
                "undo_layers",
                "permutation_layers",
            )
        ),
        "provenance",
    )
    check(len(new["fold"]) == 40, "layers")
    for i, (n, full, checks, back) in enumerate(new["fold"]):
        expected = 32 * (3 if i < 34 else 6 if i < 36 else 14 if i % 2 == 0 else 10)
        check(
            n == expected and full == 1 and checks == n - 1 and 0 <= back <= n,
            "coverage",
        )
    obs = []
    changed = []
    for z, a in zip(new["rows"], old["rows"], strict=True):
        check(
            z["ids"] == a["ids"]
            and z["nativeHash"] == a["nativeHash"]
            and z["counts"] == a["counts"],
            "same filter inputs and errors",
        )
        y = np.array(z["scores"])
        v.verify.scores(y, np.array(z["ids"]), ARMS)
        ref = np.stack([a["scores"][p.ARMS.index(k)] for k in ARMS])
        check(np.array_equal(y[:4], ref[:4]), "same original endpoints")

        def first(r):
            return np.where(r[..., 5] > r[..., 6], r[..., 3], -1)

        q = y[4:]
        x = ref[4:]
        changed.append(
            [
                np.any(q != x, axis=-1).sum(),
                (first(q) != first(x)).sum(),
                np.max(np.abs(q[..., :3] - x[..., :3])),
            ]
        )
        t = np.array(z["rounded"])
        check(
            t.shape == (32, 2, 3)
            and np.isfinite(t).all()
            and (t >= 0).all()
            and (t[..., 0] == t[..., 0].astype(int)).all()
            and (t[..., 0] <= 64 * np.array([2048, 4096])).all()
            and ((t[..., 0] > 0) == (t[..., 1] > 0)).all()
            and ((t[..., 0] > 0) == (t[..., 2] > 0)).all(),
            "rounding metadata",
        )
        obs.append(t.reshape(2, 4, 4, 2, 3))
    return np.stack(obs), np.array(changed), original, v.verify.old.sha(data)


def run(root):
    values, changed, old, new = zip(*(collect(root, j) for j in range(3)), strict=True)
    doc = json.loads((root / "pivot-lagflow.json").read_bytes())
    check(list(old) == doc["sources"], "baseline")
    all_rows = np.concatenate(values)
    n, win, maximum = np.concatenate(changed).T
    groups = []
    for i, level in enumerate(p.LEVELS):
        for h, field in enumerate(("key", "value")):
            row = doc["geometry"][i * 2 + h]
            d = all_rows[:, i, :, :, h]
            after = d[..., 0].sum(axis=(0, 2)).astype(int)
            check(
                row["layer"] == level
                and row["field"] == field
                and np.array_equal(after, after[::-1]),
                "opposite",
            )
            groups.append(
                {
                    "layer": level,
                    "field": field,
                    "total": 4 * row["elements"],
                    "before": sum(t["mismatches"] for t in row["cells"]),
                    "after": int(after.sum()),
                    "byMask": after.tolist(),
                    "max": float(d[..., 1].max()),
                    "sse": float(d[..., 2].sum()),
                }
            )
    return {
        "sources": old,
        "replay": new,
        "groups": groups,
        "differentReadouts": int(n.sum()),
        "differentChoices": int(win.sum()),
        "maxGapTokenError": float(maximum.max()),
        "readouts": 32 * 3 * 64 * 4,
    }


if __name__ == "__main__":
    result = run(p.ROOT)
    v.v.base.stats.write(p.ROOT / "pivot-lagflow-precision.json", result)
    print(result["groups"])
    print(
        result["differentReadouts"],
        result["differentChoices"],
        result["maxGapTokenError"],
    )
