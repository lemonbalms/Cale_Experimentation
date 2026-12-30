"""Descriptive sensitivity to other candidate letters inside the same stem."""

import json

import numpy as np

from experiments.cale import pivot_olive as p
from experiments.cale import pivot_olive_data as data
from experiments.cale.causal_stats import check


def summarize(pairs, letters, changes):
    other = set("ABCD") - set(letters)
    counts = np.array([sum(c in other for c in a[:-1]) for a, b in pairs])
    check(
        all({a[-1], b[-1]} == set(letters) and a[:-1] == b[:-1] for a, b in pairs),
        "pair",
    )
    check(
        all(
            x.shape == (4, len(pairs), 2) and np.isfinite(x).all()
            for x in changes.values()
        ),
        "paired design",
    )
    out = {}
    for n in sorted(set(counts)):
        mask = counts == n
        size = int(mask.sum())
        out[str(n)] = {
            "stems": size,
            "margin": {
                k: dict(zip(letters, x[:, mask].mean((0, 1)).tolist(), strict=True))
                for k, x in changes.items()
            },
        }
    for k, change in changes.items():
        for side, c in enumerate(letters):
            total = sum(v["stems"] * v["margin"][k][c] for v in out.values())
            check(
                abs(total / len(pairs) - change[:, :, side].mean()) < 1e-10,
                "strata reconstruct panel",
            )
    return out


def describe(jobs):
    result = {}
    for j, panel in enumerate(p.PANELS[1:], 1):
        changes = {}
        for i in range(j * 8 + 1, j * 8 + 8, 2):
            truth = data.endpoints(p.pairs(), i)
            gap = {
                k: data.margin(data.read(jobs, i, "values", k), truth)
                for k in data.SCORES
                if k in ("start", "end") or k.split(".")[0] in data.UNITS
            }
            for unit in data.UNITS:
                for name in p.EDGES:
                    key = unit + "." + name
                    a, b = data.EDGES[key]
                    changes.setdefault(key, []).append(gap[b] - gap[a])
        result[panel] = summarize(
            p.pairs()[j * 96 : (j + 1) * 96],
            panel[:2],
            {k: np.stack(v) for k, v in changes.items()},
        )
    return result


if __name__ == "__main__":
    jobs, meta = data.load()
    print(
        json.dumps(
            {
                "scope": "Descriptive last-cue sensitivity only. No extra tests or revised decisions.",
                "hashes": meta["hashes"],
                "panels": describe(jobs),
            },
            allow_nan=False,
            indent=2,
        )
    )
