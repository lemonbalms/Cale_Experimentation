"""Bind tokens, checkpoint banks, all masks and endpoint identity."""

import json

import numpy as np

from experiments.cale import pivot_crossroads_report as base
from experiments.cale import pivot_last_reads as p
from experiments.cale.causal_stats import check

TOKENS = [
    "49880eefec4e1dc777b874e692ab02d0dd6c221a1f29d836e86417c7c31061a1",
    "a0e2e26deb9d940cf7bb3393a4c4e3c6312f31c0db45807e5ff7fdda23956ee1",
    "bc6bf6419115d5413cfe0d36c066d0a666285ed1ae814bb72d1fc655e5017108",
]


def scores(row, ids, word):
    a = np.asarray(row["scores"])
    check(
        row["ids"] == ids.tolist()
        and base.verify.old.valid(row["nativeHash"])
        and a.shape == (len(p.ARMS), 64, 11)
        and np.isfinite(a).all(),
        "scores",
    )
    base.verify.scores(a[:, :, :9], ids, p.ARMS)
    r = np.asarray(row["rivals"])
    ties = np.asarray(row["rivalTies"])
    check(
        r.shape == (64, 2)
        and r.dtype.kind in "iu"
        and (r >= 0).all()
        and (r < 10**6).all()
        and (r != ids[:, :1]).all()
        and ties.shape == (64,)
        and ties.dtype.kind == "b",
        "rivals",
    )
    n = a[0]
    win = n[:, 3] == ids[:, 0]
    check(
        (n[:, 9 + word] == np.where(win, n[:, 6], n[:, 5])).all()
        and (
            ties
            | (n[:, 5] == n[:, 6])
            | (r[:, word] == np.where(win, n[:, 4], n[:, 3]))
        ).all(),
        "frozen competitor",
    )
    tokens = np.column_stack((ids, r))
    columns = [0, 1, 2, 9, 10]
    for k in (3, 4):
        tok = tokens[:, k]
        val = a[..., columns[k]]
        check(
            np.where(a[..., 3] == tok, val == a[..., 5], val <= a[..., 6]).all()
            and ((a[..., 4] != tok) | (val == a[..., 6])).all(),
            "rank",
        )
        for j in range(k):
            check(((tok != tokens[:, j]) | (val == a[..., columns[j]])).all(), "alias")
    for bg, (low, high) in p.PAIRS.items():
        for k, name in (("m0", low), ("m63", high)):
            check(
                np.array_equal(a[p.ARMS.index(bg + "." + k)], a[p.ARMS.index(name)]),
                "endpoint",
            )


def validate(root, j):
    raw = (root / f"pivot-732/chain-{j}.json").read_bytes()
    x = json.loads(raw)
    prior = (root / f"pivot-706/prefix-{j}.json").read_bytes()
    doc = json.loads((root / "pivot-neighbor-0-direct.json").read_bytes())
    earlier = json.loads(prior)
    check(
        base.verify.old.sha(prior) == doc["sources"]["hashes"][f"prefix-{j}.json"]
        and x["job"] == j
        and x["tokens"] == TOKENS[j]
        and x["spec"]
        == p.spec()
        == json.loads((root / "pivot-last-reads-inputs.json").read_bytes())
        and all(
            x[k] == earlier[k]
            for k in ("prior", "weights", "projection", "source", "factors")
        )
        and len(x["fold"]) == x["permutation_layers"] == x["undo_layers"] == 40
        and len(x["rows"]) == len(p.ROWS),
        "anchors",
    )
    for i, (calls, full, audits, fallback) in enumerate(x["fold"]):
        check(
            calls == p.CALLS[i]
            and full == 1
            and audits == calls - 1
            and 0 <= fallback <= calls,
            "counts",
        )
    for i, (row, (part, n)) in enumerate(zip(x["rows"], p.ROWS, strict=True)):
        scores(row, base.verify.labels(p.Panel(part), n, j), n // 2 % 2)
        check(row["rivals"] == x["rows"][i ^ 2]["rivals"], "same rivals")
    return x, base.verify.old.sha(raw)


def arrange(jobs):
    y = np.asarray([[r["scores"] for r in x["rows"]] for x in jobs], float)
    check(y.shape == (3, 32, len(p.ARMS), 64, 11), "score shape")
    return (
        y.reshape(3, 2, 2, 2, 2, 2, len(p.ARMS), 32, 2, 11)
        .transpose(1, 6, 2, 7, 0, 3, 5, 8, 4, 9)
        .reshape(2, len(p.ARMS), 192, 2, 2, 2, 2, 11)
    )
