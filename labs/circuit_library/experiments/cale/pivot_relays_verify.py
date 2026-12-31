"""Bind intervention scores to the archived donors, frozen inputs and checkpoint."""

import io
import json

import numpy as np

from experiments.cale import pivot_initials_verify as old
from experiments.cale import pivot_relays as p
from experiments.cale.causal_stats import check


def validate_scores(row, ids):
    y = np.asarray(row["scores"])
    check(
        y.shape == (len(p.ARMS), 64, 13)
        and np.isfinite(y).all()
        and row["ids"] == ids.tolist()
        and old.prior.old.valid(row["nativeHash"]),
        "rank layout",
    )
    old.prior.scores(y[:, :, :9], ids, p.ARMS)
    toks = np.column_stack([ids, np.tile([52, 34, 32, 35], (64, 1))])
    z = y[..., [0, 1, 2, 9, 10, 11, 12]]
    check(
        (np.diff(np.sort(toks, axis=1), axis=1) > 0).all()
        and np.where(
            y[..., 3, None] == toks, z == y[..., 5, None], z <= y[..., 6, None]
        ).all()
        and ((y[..., 4, None] != toks) | (z == y[..., 6, None])).all()
        and ((z > z[..., :1]).sum(-1) <= y[..., 7]).all()
        and ((z == z[..., :1]).sum(-1) <= y[..., 8]).all(),
        "all fixed rivals",
    )
    for source in ("same", "far"):
        check(np.array_equal(y[p.ARMS.index(source + ".sum")], y[3]), "summed path")
    return y


def check_projection(geom):
    check(
        geom.shape == (64, 2, 64, 3)
        and np.isfinite(geom).all()
        and np.array_equal(geom[::2], geom[1::2]),
        "reciprocal projections",
    )
    a, b, r = np.moveaxis(geom, -1, 0)
    check(
        (a > 0).all()
        and np.array_equal(a[:, 0], a[:, 1])
        and (r >= 0).all()
        and np.allclose(a, b * b + r, rtol=1e-10, atol=1e-10),
        "orthogonal split",
    )


def shard(root, j, ref):
    dest = root / "pivot-745"
    data = (dest / f"chain-{j}.json").read_bytes()
    obj = json.loads(data)
    raw = (dest / f"directions-{j}.npy").read_bytes()
    vector = np.load(io.BytesIO(raw), allow_pickle=False)
    tokens = json.loads((root / "pivot-relays-tokens.json").read_bytes())
    check(
        len(set(tokens)) == 3
        and all(old.prior.old.valid(k) for k in tokens)
        and obj["tokens"] == tokens[j]
        and obj["job"] == j
        and obj["directions"] == old.sha(raw)
        and obj["spec"]
        == p.spec()
        == json.loads((root / "pivot-relays-inputs.json").read_bytes())
        and all(obj[k] == ref[k] for k in ("weights", "prior", "source"))
        and len(obj["rows"]) == p.N
        and obj["permutation_layers"] == obj["undo_layers"] == len(obj["fold"]) == 40,
        "artifact identity",
    )
    check(
        vector.shape == (2, 2, 8192)
        and vector.dtype == np.float64
        and np.isfinite(vector).all()
        and (np.linalg.norm(vector, axis=2) > 0).all()
        and not np.array_equal(*vector),
        "direction file",
    )
    for k, idx in enumerate(p.SOURCE):
        check(
            obj["rows"][k] == {"nativeHash": ref["rows"][idx]["nativeHash"]},
            "donor replay",
        )
    for expected, (actual, full, audits, back) in zip(
        p.CALLS, obj["fold"], strict=True
    ):
        check(
            actual == expected == audits + 1 and full == 1 and 0 <= back <= actual,
            "expert audit",
        )
    rows = obj["rows"][len(p.SOURCE) :]
    y = np.stack(
        [
            validate_scores(r, old.prior.labels(p.Panel(c), n, j))
            for r, (c, n, _) in zip(rows, p.ROWS, strict=True)
        ]
    )
    g = np.stack([r["geometry"] for r in rows])
    check_projection(g)
    return y, g, vector, old.sha(data), old.sha(raw)


def load(root):
    ref, seal = old.validate(root, 0)
    y, g, vec, sources, hashes = zip(
        *(shard(root, j, ref) for j in range(3)), strict=True
    )
    check(
        len(set(hashes)) == 1 and all(np.array_equal(v, vec[0]) for v in vec),
        "same basis",
    )
    d = vec[0].reshape(2, -1)
    norms = np.linalg.norm(d, axis=1)
    return (
        old.arrange(np.stack(y)),
        old.arrange(np.stack(g))[:, 0],
        {
            "source": seal,
            "shards": list(sources),
            "directions": hashes[0],
            "norms": norms.tolist(),
            "cosine": float(d[0] @ d[1] / np.prod(norms)),
        },
    )
