"""Recover raw study 771 trajectories and verify isolated transfer and file identity."""

import json

import numpy as np

from experiments.cale import pivot_lagtap as p
from experiments.cale import pivot_scanwrites_verify as v
from experiments.cale.causal_stats import check

verify = v.base.verify


def validate(root, j):
    raw = (root / f"pivot-771/chain-{j}.json").read_bytes()
    x = json.loads(raw)
    prior = (root / f"pivot-706/prefix-{j}.json").read_bytes()
    doc = json.loads((root / "pivot-neighbor-0-direct.json").read_bytes())
    earlier = json.loads(prior)
    tokens = json.loads((root / "pivot-lagtap-tokens.json").read_bytes())
    check(
        verify.old.sha(prior) == doc["sources"]["hashes"][f"prefix-{j}.json"]
        and x["job"] == j
        and x["tokens"] == tokens[j]
        and len(tokens) == len(set(tokens)) == 3
        and all(verify.old.valid(k) for k in tokens)
        and x["filters"] == v.FILTERS
        and x["archive"] == p.SHA
        and x["spec"]
        == p.spec()
        == json.loads((root / "pivot-lagtap-inputs.json").read_bytes())
        and all(x[k] == earlier[k] for k in ("prior", "weights", "source"))
        and len(x["fold"]) == x["permutation_layers"] == x["undo_layers"] == 40
        and len(x["rows"]) == len(p.ROWS),
        "anchors",
    )
    for i, (n, full, audits, fallback) in enumerate(x["fold"]):
        check(
            n == p.CALLS[i] and full == 1 and audits == n - 1 and 0 <= fallback <= n,
            "coverage",
        )
    for row, (part, n) in zip(x["rows"], p.ROWS, strict=True):
        ids = verify.labels(p.Panel(part), n, j)
        check(
            row["ids"] == ids.tolist() and verify.old.valid(row["nativeHash"]), "labels"
        )
        y = np.asarray(row["scores"])
        verify.scores(y, ids, p.ARMS)
        for arm in p.BASE:
            check(
                np.array_equal(y[p.ARMS.index(arm)], y[p.ARMS.index("reload." + arm)]),
                "all endpoints restored",
            )
        norms = np.asarray(row["norms"])
        check(
            norms.shape == (4, 4, 2) and np.isfinite(norms).all() and (norms > 0).all(),
            "norms",
        )
        audit(np.asarray(row["counts"]))
    return x, verify.old.sha(raw)


def audit(a):
    check(a.shape == (4, 6, 2, 3) and a.dtype.kind in "iu" and (a >= 0).all(), "counts")
    total, lo, hi = np.moveaxis(a, -1, 0)
    check(
        (hi <= [2048, 4096]).all()
        and (lo <= hi).all()
        and (lo * 63 + hi <= total).all()
        and (hi * 63 + lo >= total).all(),
        "count range",
    )
    check(
        (a[:, 2] == 0).all()
        and (lo[:, [0, 1, 3, 4, 5]] > 0).all()
        and np.array_equal(a[:, 0], a[:, -1]),
        "lag and recovery",
    )


def collect(root):
    jobs, hashes = zip(*(validate(root, j) for j in range(3)), strict=True)
    y = np.asarray([[row["scores"] for row in j["rows"]] for j in jobs], float)
    a = (
        y.reshape(3, 2, 2, 2, 2, 2, len(p.ARMS), 32, 2, 9)
        .transpose(1, 6, 2, 7, 0, 3, 5, 8, 4, 9)
        .reshape(2, len(p.ARMS), 192, 2, 2, 2, 2, 9)
    )
    counts = np.asarray([r["counts"] for j in jobs for r in j["rows"]]).reshape(
        -1, 2, 2, 6, 2, 3
    )
    f = np.asarray([r["norms"] for j in jobs for r in j["rows"]])
    ratio = np.sqrt(f[..., 1] / f[..., 0])
    return a, {
        "sources": hashes,
        "archive": p.SHA,
        "filters": v.FILTERS,
        "normRange": [float(ratio.min()), float(ratio.max())],
        "sums": counts[..., 0].sum(0).tolist(),
        "min": counts[..., 1].min(0).tolist(),
        "max": counts[..., 2].max(0).tolist(),
    }
