"""Verify the serialized effects before combining independent shards."""

import hashlib
import io
import json

import numpy as np

from experiments.cale import pivot_initials as p
from experiments.cale import pivot_neighbor_verify as prior
from experiments.cale.causal_stats import check


def sha(data):
    return hashlib.sha256(data).hexdigest()


def scores(row, ids):
    y = np.asarray(row["scores"])
    check(
        y.shape == (len(p.ARMS), 64, 13)
        and np.isfinite(y).all()
        and row["ids"] == ids.tolist()
        and prior.old.valid(row["nativeHash"]),
        "shape and letters",
    )
    prior.scores(y[:, :, :9], ids, p.ARMS)
    tokens = np.concatenate(
        [ids, np.tile([ord(c) - 33 for c in p.LETTERS], (64, 1))], axis=1
    )
    check((np.diff(np.sort(tokens, axis=1), axis=1) > 0).all(), "disjoint controls")
    z = y[..., [0, 1, 2, 9, 10, 11, 12]]
    win = y[..., 3, None] == tokens
    nxt = y[..., 4, None] == tokens
    check(
        np.where(win, z == y[..., 5, None], z <= y[..., 6, None]).all()
        and (~nxt | (z == y[..., 6, None])).all()
        and ((z > z[..., :1]).sum(-1) <= y[..., 7]).all()
        and ((z == z[..., :1]).sum(-1) <= y[..., 8]).all(),
        "bound fixed rivals",
    )


def geometry(data, basis):
    check(
        basis.shape == (32, 2, 8192)
        and basis.dtype == np.float64
        and np.isfinite(basis).all(),
        "basis layout",
    )
    flat = basis.reshape(32, -1)
    norm = np.linalg.norm(flat, axis=1)
    check((norm > 0).all(), "nonzero directions")
    # Mean projection of example displacements must match the dot product of
    # the actual saved donor and recipient means. Checks both orientation and fold.
    expected = (flat * flat[::-1]).sum(1) / norm[::-1]
    z = np.asarray([row["geometry"] for row in data])
    check(
        z.shape == (64, 64, 3)
        and np.isfinite(z).all()
        and np.array_equal(z[::2], z[1::2]),
        "symmetric split",
    )
    a, b, r = z[::2].transpose(2, 0, 1)
    check(
        (a > 0).all()
        and (r >= 0).all()
        and np.allclose(a, r + b * b, rtol=1e-10, atol=1e-10)
        and np.allclose(b.mean(1), expected, rtol=1e-10, atol=1e-10)
        and (norm**2 <= a.mean(1) + 1e-8).all(),
        "donor identity",
    )


def validate(root, j):
    dest = root / "pivot-738"
    raw = (dest / f"chain-{j}.json").read_bytes()
    obj = json.loads(raw)
    axis = (dest / f"directions-{j}.npy").read_bytes()
    ancestor = (root / f"pivot-706/prefix-{j}.json").read_bytes()
    ref = json.loads(ancestor)
    prev = json.loads((root / "pivot-neighbor-0-direct.json").read_bytes())
    tokens = json.loads((root / "pivot-initials-tokens.json").read_bytes())
    check(
        len(set(tokens)) == 3
        and all(prior.old.valid(h) for h in tokens)
        and obj["tokens"] == tokens[j]
        and obj["job"] == j
        and obj["directions"] == sha(axis)
        and obj["spec"]
        == p.spec()
        == json.loads((root / "pivot-initials-inputs.json").read_bytes())
        and prev["sources"]["hashes"][f"prefix-{j}.json"] == sha(ancestor)
        and all(obj[k] == ref[k] for k in ("weights", "source", "prior"))
        and len(obj["rows"]) == 64
        and obj["permutation_layers"] == obj["undo_layers"] == len(obj["fold"]) == 40,
        "identity",
    )
    for calls, (actual, full, audits, fallback) in zip(
        p.CALLS, obj["fold"], strict=True
    ):
        check(
            actual == calls == audits + 1 and full == 1 and 0 <= fallback <= calls,
            "expert checks",
        )
    for row, (ctx, n, _) in zip(obj["rows"], p.ROWS, strict=True):
        scores(row, prior.labels(p.Panel(ctx), n, j))
    geometry(obj["rows"], np.load(io.BytesIO(axis), allow_pickle=False))
    return obj, sha(raw)


def arrange(y):
    # [job, context, block, panel, wording, cue, style, arm, stem group, placement, statistic]
    check(y.shape[:2] == (3, 64) and y.shape[3] == 64, "array order")
    return (
        y.reshape(3, 2, 2, 2, 2, 2, 2, y.shape[2], 32, 2, -1)
        .transpose(1, 4, 5, 6, 7, 2, 8, 0, 3, 9, 10)
        .reshape(8, 2, y.shape[2], 192, 2, 2, -1)
    )


def load(root):
    jobs, hashes = zip(*(validate(root, j) for j in range(3)), strict=True)
    scores = arrange(np.asarray([[r["scores"] for r in j["rows"]] for j in jobs]))
    axes = arrange(np.asarray([[[r["geometry"]] for r in j["rows"]] for j in jobs]))
    return (
        scores,
        axes[:, 0, 0],
        {
            "sources": list(hashes),
            "directions": [j["directions"] for j in jobs],
            "tokens": [j["tokens"] for j in jobs],
        },
    )
