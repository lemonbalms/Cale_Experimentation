"""Validate source provenance, disjoint panels, restored weights, routers and prior runs."""

import json

import numpy as np

from experiments.cale import pivot_readstage_verify as previous
from experiments.cale import pivot_routesplit as p
from experiments.cale.causal_stats import check

old = previous.old
KEYS = (*p.BASE, *p.RULES)
COLUMNS = {
    "bytes": 1048576,
    "rows": 2048,
    "sha": "6ec214a8c01e1f10a07c6f4a6676951ce1d15cde3920d791225de5ae28550d69",
}


def routing(row):
    r = row["routers"]
    check(set(r) == set(KEYS) and r["1"] == r["undo"], "router evidence")
    idx = np.array([r[k]["ids"] for k in KEYS])
    weights = np.array([r[k]["weights"] for k in KEYS])
    check(
        idx.shape == weights.shape == (len(KEYS), 64, 8)
        and idx.dtype.kind in "iu"
        and idx.min() >= 0
        and idx.max() < 256
        and (np.diff(np.sort(idx, axis=-1), axis=-1) > 0).all(),
        "eight distinct experts",
    )
    check(
        np.isfinite(weights).all()
        and weights.min() >= 0
        and weights.max() <= 1
        and (weights.sum(-1) > 0).all()
        and (np.diff(weights, axis=-1) <= 0).all(),
        "finite top weights",
    )
    return np.stack((idx, weights), -1)


def scores(row, ids, *, p=p):
    y = np.asarray(row["scores"])
    check(
        y.shape == (len(p.ARMS), 64, 14)
        and row["ids"] == ids.tolist()
        and np.isfinite(y).all()
        and old.prior.old.valid(row["nativeHash"]),
        "record",
    )
    old.prior.scores(y[:, :, :9], ids, p.ARMS)
    extra = np.column_stack([ids, np.tile([32, 33, 34, 35, 52], (64, 1))])
    z = y[..., [0, 1, 2, 9, 10, 11, 12, 13]]
    unique = np.ones(extra.shape, dtype=bool)
    for n in range(3, 8):
        same = extra[:, :n] == extra[:, n, None]
        unique[:, n] = ~same.any(1)
        check((~same | (z[..., :n] == z[..., n, None])).all(), "duplicated score")
    check(
        np.where(
            y[..., 3, None] == extra, z == y[..., 5, None], z <= y[..., 6, None]
        ).all()
        and ((y[..., 4, None] != extra) | (z == y[..., 6, None])).all()
        and (((z > z[..., :1]) & unique).sum(-1) <= y[..., 7]).all()
        and (((z == z[..., :1]) & unique).sum(-1) <= y[..., 8]).all(),
        "A through D and U ranks",
    )
    return y


def shard(
    root,
    j,
    reference,
    *,
    p=p,
    number=811,
    tag="routesplit",
    parent=801,
    same_anchor=False,
):
    data = (root / f"pivot-{number}/chain-{j}.json").read_bytes()
    obj = json.loads(data)
    tokens = json.loads((root / f"pivot-{tag}-tokens.json").read_bytes())
    ref = json.loads((root / f"pivot-706/prefix-{j}.json").read_bytes())
    check(
        obj["job"] == j
        and obj["artifact"] == p.bundle.SHA
        and obj["spec"]
        == p.spec()
        == json.loads((root / f"pivot-{tag}-inputs.json").read_bytes())
        and obj["tokens"] == tokens[j]
        and len(set(tokens)) == 3
        and all(old.prior.old.valid(t) for t in tokens)
        and all(obj[k] == ref[k] for k in ("prior", "weights", "source"))
        and obj["permutation_layers"] == obj["undo_layers"] == len(obj["fold"]) == 40
        and len(obj["rows"]) == p.N,
        "provenance",
    )
    for n, (actual, full, audits, back) in zip(p.CALLS, obj["fold"], strict=True):
        check(
            n == actual == audits + 1 and full == 1 and 0 <= back <= n, "expert calls"
        )
    y = np.stack(
        [scores(a, np.array(p.labels(j, i)), p=p) for i, a in enumerate(obj["rows"])]
    )
    check(np.array_equal(y[:, 0], y[:, 1]), "low replay")
    check(
        obj["weights"]["source38"]
        == "4ba3386f55e836b3ffb1dcaeb21193b02972d995ef3e4f8ac189d495679592f0",
        "output weights",
    )
    disk = obj["archive"]
    check(
        disk["bytes"] == 16384
        and all(old.prior.old.valid(disk[k]) for k in ("sha", "slice")),
        "mean file",
    )
    geometry = np.asarray(obj["geometry"])
    check(
        geometry.shape == (p.N, 64, 5)
        and np.isfinite(geometry).all()
        and (geometry[:, :, :4] >= 0).all()
        and np.allclose(
            geometry[:, :, 0],
            geometry[:, :, 1] + geometry[:, :, 2],
            atol=1e-10,
            rtol=1e-10,
        )
        and abs(geometry[0, :, 4].mean() - 1) < 1e-6,
        "orthogonal",
    )
    prior = (root / f"pivot-{parent}/chain-{j}.json").read_bytes()
    check(
        old.sha(prior) == reference["hashes"][j] and disk == reference["archive"],
        "prior measurements",
    )

    anchor = json.loads(prior)["rows"][0]
    past = dict(zip(p.prior.ARMS, anchor["scores"], strict=True))
    overlap = {k: k for k in ("native", "clean", *p.BASE)}
    for rule in p.RULES:
        overlap[rule + ".pre"] = "att38." + rule
        overlap[rule + ".exit"] = "exit38." + rule
    if same_anchor:
        overlap = {k: k for k in p.prior.ARMS}
        check(anchor["routers"] == obj["rows"][0]["routers"], "anchor routing")
    check(
        obj["columns"] == COLUMNS
        and anchor["nativeHash"] == obj["rows"][0]["nativeHash"],
        "columns and anchor",
    )
    check(
        all(np.array_equal(y[0, p.ARMS.index(k)], past[v]) for k, v in overlap.items()),
        "anchored states",
    )
    for a, b in (("8", "high.p2"), ("15", "reinstall"), ("1", "undo")):
        check(
            np.array_equal(y[:, p.ARMS.index(a)], y[:, p.ARMS.index(b)]),
            "restored scores",
        )
    routes = np.stack([routing(row) for row in obj["rows"]])
    return y[1:], old.sha(data), routes[1:]


def order(jobs):
    raw = np.stack(jobs, axis=3)
    z = raw.reshape(p.N - 1, raw.shape[1], 192, *raw.shape[4:])
    tail = z.shape[3:]
    a = (
        z[:36]
        .reshape(4, 9, z.shape[1], 192, *tail)
        .transpose(1, 2, 0, 3, *range(4, 4 + len(tail)))
    )
    return a.reshape(9, z.shape[1], 768, *tail), z[36:]


def collect(root):
    ref = json.loads((root / "pivot-readstage.json").read_bytes())
    archive = json.loads((root / "pivot-readpair.json").read_bytes())
    check(archive["archive"] == COLUMNS, "prior column archive")
    jobs, hashes, routers = zip(*(shard(root, j, ref) for j in range(3)), strict=True)
    data, checks = order(jobs)
    routes, _ = order(routers)
    check(
        data.shape == (9, len(p.ARMS), 768, 14)
        and routes.shape == (9, len(KEYS), 768, 8, 2),
        "alignment",
    )
    return (
        data,
        checks,
        routes,
        {
            "spec": p.spec(),
            "hashes": hashes,
            "archive": ref["archive"],
            "columns": COLUMNS,
        },
    )
