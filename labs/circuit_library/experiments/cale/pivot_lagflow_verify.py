"""Verify source, task alignment, crossed filters and physical restores."""

import json

import numpy as np

from experiments.cale import pivot_lagflow as p
from experiments.cale import pivot_scanwrites_verify as v
from experiments.cale.causal_stats import check

verify = v.base.verify


def validate(root, j):
    raw = (root / f"pivot-786/chain-{j}.json").read_bytes()
    x = json.loads(raw)
    prior = (root / f"pivot-706/prefix-{j}.json").read_bytes()
    doc = json.loads((root / "pivot-neighbor-0-direct.json").read_bytes())
    earlier = json.loads(prior)
    tokens = json.loads((root / "pivot-lagflow-tokens.json").read_bytes())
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
        == json.loads((root / "pivot-lagflow-inputs.json").read_bytes())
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
                all(
                    np.array_equal(y[p.ARMS.index(arm)], y[p.ARMS.index(k + "." + arm)])
                    for k in ("m0", "undo", "reload")
                ),
                "all endpoints restored",
            )
        norms = np.asarray(row["norms"])
        check(
            norms.shape == (8, 2) and np.isfinite(norms).all() and (norms > 0).all(),
            "norms",
        )
        audit(np.asarray(row["counts"]))
    return x, verify.old.sha(raw)


def audit(obs):
    check(
        obs.shape == (32, 2, 6) and (obs >= 0).all() and np.isfinite(obs).all(),
        "filter audit",
    )
    a = obs.reshape(2, 4, 4, 2, 6)
    n = 64 * np.array([2048, 4096])
    for j in (0, 4):
        z = a[..., j]
        check((z == np.floor(z)).all() and (z <= n).all(), "integer count")
    check(
        ((a[..., 0] > 0) == (a[..., 1] > 0)).all()
        and ((a[..., 0] > 0) == (a[..., 3] > 0)).all()
        and ((a[..., 4] > 0) == (a[..., 5] > 0)).all()
        and (a[..., 2] > 0).all(),
        "energy",
    )
    # Shape [layer, bits, natural arm, field, statistic].
    # Complementing both bits while reversing donor and source gives the same
    # sequence, so arithmetic errors and raw energy agree exactly.
    opposite = a[:, :, [2, 3, 0, 1]]
    check(
        np.array_equal(a[..., :4], opposite[:, ::-1, ..., :4])
        and np.array_equal(a[:, 3, ..., 4:], opposite[:, 3, ..., 4:])
        and not a[:, 0, ..., 4:].any(),
        "factorial endpoints",
    )
    return a


def local_geometry(obs):
    # Use the distance from the reverse experiment to obtain the third side.
    # For v0, v1, v2, v3, v1 on this side is v2 on the other.
    results = []
    for i, level in enumerate(p.LEVELS):
        for j, field in enumerate(("key", "value")):
            z = obs[:, i, :, :, j, :]
            n = obs.shape[0] * 4 * 64 * (2048 if j == 0 else 4096)
            mismatches, sse, energy, _, changed, dist = z.sum((0, 2)).T
            geometry = []
            for m in range(4):
                dot = (dist[m] + dist[3] - dist[3 - m]) / 2
                cos = dot / np.sqrt(dist[m] * dist[3]) if dist[m] * dist[3] else None
                check(cos is None or abs(cos) <= 1.00000001, "triangle")
                geometry.append(
                    {
                        "bits": m,
                        "changed": int(changed[m]),
                        "norm2": float(dist[m]),
                        "cosine": None if cos is None else float(cos),
                        "projection": float(dot / dist[3]) if dist[3] else None,
                        "mismatches": int(mismatches[m]),
                        "maxAbs": float(z[:, m, :, 3].max()),
                        "relativeError": float(np.sqrt(sse[m] / energy[m])),
                    }
                )
            results.append(
                {"layer": level, "field": field, "elements": n, "cells": geometry}
            )
    return results


def collect(root):
    jobs, hashes = zip(*(validate(root, j) for j in range(3)), strict=True)
    y = np.asarray([[row["scores"] for row in j["rows"]] for j in jobs], float)
    a = (
        y.reshape(3, 2, 2, 2, 2, 2, len(p.ARMS), 32, 2, 9)
        .transpose(1, 6, 2, 7, 0, 3, 5, 8, 4, 9)
        .reshape(2, len(p.ARMS), 192, 2, 2, 2, 2, 9)
    )
    crossed = np.stack(
        [audit(np.asarray(row["counts"])) for j in jobs for row in j["rows"]]
    )
    f = np.asarray([r["norms"] for j in jobs for r in j["rows"]])
    ratio = np.sqrt(f[..., 1] / f[..., 0])
    return a, {
        "sources": hashes,
        "archive": p.SHA,
        "filters": v.FILTERS,
        "normRange": [float(ratio.min()), float(ratio.max())],
        "geometry": local_geometry(crossed),
    }
