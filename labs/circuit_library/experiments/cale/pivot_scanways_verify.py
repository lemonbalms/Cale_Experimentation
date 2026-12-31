"""Bind the archived filter taps, both competitors, all masks and low endpoints."""

import json

import numpy as np

from experiments.cale import pivot_crossroads_report as base
from experiments.cale import pivot_scanways as p
from experiments.cale.causal_stats import check

FILTERS = [
    "938837f853b1a45a83320d0353ae6ec9002ecff17f8de0d2ab2f46a5ce20972c",
    "21a304bddac385498815e220e54a4a9d608d4e8d67245e3b31c3afac50ee2c91",
    "61c1838f1e5930bc61dc418e6173f462e0e454813dbab641ed3dc1bb8e85a342",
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
    taps = np.asarray(row["taps"])
    check(
        taps.shape == (6, 3)
        and taps.dtype.kind in "ui"
        and (taps[:, 1] == 0).all()
        and (taps[:, [0, 2]] > 0).all()
        and (taps <= 64 * 8192).all(),
        "two tap controls",
    )
    for bg, (lo, _) in p.PAIRS.items():
        check(
            np.array_equal(a[p.ARMS.index(p.label(bg, 0))], a[p.ARMS.index(lo)]),
            "matched endpoint",
        )


def validate(root, j):
    raw = (root / f"pivot-749/chain-{j}.json").read_bytes()
    x = json.loads(raw)
    prior = (root / f"pivot-706/prefix-{j}.json").read_bytes()
    doc = json.loads((root / "pivot-neighbor-0-direct.json").read_bytes())
    earlier = json.loads(prior)
    tokens = json.loads((root / "pivot-scanways-tokens.json").read_bytes())
    check(
        base.verify.old.sha(prior) == doc["sources"]["hashes"][f"prefix-{j}.json"]
        and x["job"] == j
        and x["tokens"] == tokens[j]
        and len(set(tokens)) == 3
        and x["filters"] == FILTERS
        and x["spec"]
        == p.spec()
        == json.loads((root / "pivot-scanways-inputs.json").read_bytes())
        and all(x[k] == earlier[k] for k in ("prior", "weights", "source"))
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
