"""Check a complete bidirectional cut down to each endpoint and leaf."""

import json

import numpy as np

from experiments.cale import pivot_scanwrites_verify as v
from experiments.cale import pivot_writebridge as p
from experiments.cale.causal_stats import check

verify = v.base.verify


def validate(root, j):
    raw = (root / f"pivot-796/chain-{j}.json").read_bytes()
    x = json.loads(raw)
    prior = (root / f"pivot-706/prefix-{j}.json").read_bytes()
    doc = json.loads((root / "pivot-neighbor-0-direct.json").read_bytes())
    earlier = json.loads(prior)
    tokens = json.loads((root / "pivot-writebridge-tokens.json").read_bytes())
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
        == json.loads((root / "pivot-writebridge-inputs.json").read_bytes())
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
        check(row["checks"] == [88] * 4, "suffix check counts")
        endpoints(dict(zip(p.ARMS, y, strict=True)))
        norms = np.asarray(row["norms"])
        check(
            norms.shape == (24, 2) and np.isfinite(norms).all() and (norms > 0).all(),
            "rotation audit",
        )
    return x, verify.old.sha(raw)


def endpoints(z):
    for a, b in p.PAIRS.values():
        for lo, hi in ((a, b), (b, a)):
            check(
                all(
                    np.array_equal(z[mode + "." + lo], z[target])
                    for mode, target in (("undo", lo), ("m0", lo), ("m31", hi))
                ),
                "natural endpoints",
            )
        for key, edges in (*p.GRID.items(), *p.SPLIT.items()):
            (other,) = [
                k
                for k, e in (*p.GRID.items(), *p.SPLIT.items())
                if set(e) == p.CORE - set(edges)
            ]
            check(
                np.array_equal(z[key + "." + a], z[other + "." + b]),
                "complement identity",
            )


def collect(root):
    jobs, hashes = zip(*(validate(root, j) for j in range(3)), strict=True)
    y = np.asarray([[row["scores"] for row in j["rows"]] for j in jobs], float)
    a = (
        y.reshape(3, 2, 2, 2, 2, 2, len(p.ARMS), 32, 2, 9)
        .transpose(1, 6, 2, 7, 0, 3, 5, 8, 4, 9)
        .reshape(2, len(p.ARMS), 192, 2, 2, 2, 2, 9)
    )
    f = np.asarray([r["norms"] for j in jobs for r in j["rows"]])
    ratio = np.sqrt(f[..., 1] / f[..., 0])
    return a, {
        "sources": hashes,
        "archive": p.SHA,
        "filters": v.FILTERS,
        "normRange": [float(ratio.min()), float(ratio.max())],
        "suffixComparisons": sum(sum(row["checks"]) for j in jobs for row in j["rows"]),
    }
