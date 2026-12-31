"""Check the held-out inputs, exact endpoints, model identity and raw head errors."""

import json

import numpy as np

from experiments.cale import pivot_crossroads_report as base
from experiments.cale import pivot_sluice as p
from experiments.cale.causal_stats import check

TOKENS = (
    "58e02d3f32578552831d1d9d09e1c80e4f6233927d8b8d2703c59fdb62c06f5a",
    "362f10d1da70f453fea75965075097b236ec706a746df0d6017a9b5bd54fd389",
    "e522116996cc718b6104e89e6e01e7ac34abe75e8d2295aaf4f8a12e50592e00",
)


def signal(row):
    data = row["signal"]
    delta = np.asarray(data["delta"], float)
    err = np.asarray(data["errors"], float)
    check(
        delta.shape == (64, 256)
        and err.shape == (32, 64)
        and np.isfinite(delta).all()
        and np.isfinite(err).all()
        and (err >= 0).all()
        and not err[31].any()
        and np.allclose(err[0], (delta**2).sum(-1), rtol=1e-12, atol=1e-14),
        "head displacement",
    )
    return delta, err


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
    for u, v in (("mix0", "native"), ("mix31", "tip")):
        check(np.array_equal(a[p.ARMS.index(u)], a[p.ARMS.index(v)]), "replay")


def validate(root, j):
    raw = (root / f"pivot-726/chain-{j}.json").read_bytes()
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
        == json.loads((root / "pivot-sluice-inputs.json").read_bytes())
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
        signal(row)
    return x, base.verify.old.sha(raw)


def arrange(jobs):
    # Keep one independent index per stem; column 2*i and 2*i+1 share it.
    def layout(x):
        n = x.shape[2]
        return (
            x.reshape(3, 2, 2, 2, 2, 2, n, 32, 2)
            .transpose(1, 6, 2, 7, 0, 3, 5, 8, 4)
            .reshape(2, n, 192, 2, 2, 2, 2)
        )

    y = np.asarray([[r["scores"] for r in x["rows"]] for x in jobs])
    check(y.shape == (3, 32, len(p.ARMS), 64, 11), "paths")
    y = np.stack([layout(y[..., i]) for i in range(11)], -1)
    errors = np.asarray(
        [[row["signal"]["errors"] for row in x["rows"]] for x in jobs], float
    )
    deltas = np.asarray(
        [[row["signal"]["delta"] for row in x["rows"]] for x in jobs], float
    )
    donor = deltas[:, [p.donor(j) for j in range(32)]].mean(2, keepdims=True)
    projection = (deltas * donor).sum(-1)
    reference = (donor**2).sum(-1)
    check((reference > 0).all(), "donor")
    lengths = errors[:, :, 0]
    norm = np.sqrt(reference * lengths)
    cosine = np.divide(projection, norm, out=np.zeros_like(projection), where=norm > 0)
    check((abs(cosine) <= 1 + 1e-10).all(), "cosine")
    return (
        y,
        layout(errors),
        layout(np.stack((cosine, projection**2 / reference), axis=2)),
    )
