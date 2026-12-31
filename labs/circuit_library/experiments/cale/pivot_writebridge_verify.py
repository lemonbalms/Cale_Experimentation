"""Check a complete bidirectional cut down to each endpoint and leaf."""

import json

import numpy as np

from experiments.cale import pivot_scanwrites_verify as v
from experiments.cale import pivot_writebridge as p
from experiments.cale.causal_stats import check

verify = v.base.verify


def validate(root, j, p=p, tag="writebridge", num=796, rotations=24, cohort=None):
    label = "" if cohort is None else f"{cohort}-"
    raw = (root / f"pivot-{num}/chain-{label}{j}.json").read_bytes()
    x = json.loads(raw)
    prior = (root / f"pivot-706/prefix-{j}.json").read_bytes()
    doc = json.loads((root / "pivot-neighbor-0-direct.json").read_bytes())
    earlier = json.loads(prior)
    tokens = json.loads((root / f"pivot-{tag}-tokens.json").read_bytes())
    if cohort is not None:
        check(
            len(tokens) == p.COHORTS
            and all(len(r) == 3 for r in tokens)
            and len({t for r in tokens for t in r}) == 3 * p.COHORTS,
            "cohort tokens",
        )
        tokens = tokens[cohort]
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
        == json.loads((root / f"pivot-{tag}-inputs.json").read_bytes())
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
        panel = p.Panel(part) if cohort is None else p.Panel(part, cohort)
        ids = verify.labels(panel, n, j)
        check(
            row["ids"] == ids.tolist() and verify.old.valid(row["nativeHash"]), "labels"
        )
        y = np.asarray(row["scores"])
        verify.scores(y, ids, p.ARMS)
        check(
            row["checks"] == [len(p.PAIRS) * (len(p.GRID) + len(p.SPLIT))] * 4,
            "suffix check counts",
        )
        endpoints(dict(zip(p.ARMS, y, strict=True)), p)
        norms = np.asarray(row["norms"])
        check(
            norms.shape == (rotations, 2)
            and np.isfinite(norms).all()
            and (norms > 0).all(),
            "rotation audit",
        )
    return x, verify.old.sha(raw)


def endpoints(z, p=p):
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


def collect(root, p=p, **opts):
    jobs, hashes = zip(*(validate(root, j, p, **opts) for j in range(3)), strict=True)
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
