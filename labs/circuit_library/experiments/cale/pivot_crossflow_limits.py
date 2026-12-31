"""Post-hoc descriptions of pre-registered gates and overlapping changes of answer."""

import hashlib
import json

import numpy as np

from experiments.cale import pivot_crossflow as p
from experiments.cale.causal_stats import check


def eligibility(y):
    check(y.shape == (96, 8), "original layout")
    gap = y[:, 0] - np.where(y[:, 0] == y[:, 4], y[:, 5], y[:, 4])
    groups = gap.reshape(4, 24)
    wins = (groups > 0).sum(1)
    means = groups.mean(1)
    return {
        "wins": int(wins.sum()),
        "quarters": wins.tolist(),
        "positive": bool(means.min() > 0),
        "ok": bool(wins.sum() >= 80 and wins.min() >= 17 and means.min() > 0),
    }


def overlap(y, swap, value):
    def hit(x):
        return (x[:, 0] == x[:, 4]) & (x[:, 4] > x[:, 5])

    before, a, b = map(hit, (y, swap, value))
    return {
        "same": int((a == b).sum()),
        "commonLoss": int((before & ~a & ~b).sum()),
        "commonGain": int((~before & a & b).sum()),
        "n": len(y),
    }


def inspect(root, doc):
    workers = []
    for j in range(3):
        name = f"pivot-632/trace-{j}.json"
        raw = (root / name).read_bytes()
        check(hashlib.sha256(raw).hexdigest() == doc["hashes"][name], "score digest")
        workers.append(json.loads(raw)["rows"])

    def grid(i, z, read, key):
        return np.array(
            [workers[n % 3][i][read][key][n // 3 * 2 + z] for n in range(96)]
        )

    gates = [
        eligibility(grid(i, z, "live", "native")) for i in range(48) for z in (0, 1)
    ]
    totals = [{r: [] for r in p.READS} for _ in range(3)]
    for n, row in enumerate(doc["rows"]):
        i, z = divmod(n, 2)
        check(
            gates[n]["wins"] == row["live"]["events"]["native"]["wins"]
            and (gates[n]["ok"] and gates[n ^ 2]["ok"]) == row["eligible"],
            "paired eligibility",
        )
        for r in p.READS:
            totals[row["context"]][r].append(
                overlap(*(grid(i, z, r, k) for k in ("native", "swap", "value")))
            )
    summary = []
    for ctx in totals:
        summary.append(
            {r: {k: sum(v[k] for v in ctx[r]) for k in ctx[r][0]} for r in p.READS}
        )
    return {"gates": gates, "overlap": summary}
