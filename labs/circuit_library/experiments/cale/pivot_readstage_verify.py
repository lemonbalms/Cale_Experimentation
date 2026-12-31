"""Verify independent cohorts, extraction anchors and exact internal interventions."""

import json

import numpy as np

from experiments.cale import pivot_lettergate_report as ref
from experiments.cale import pivot_readstage as p
from experiments.cale.causal_stats import check

r = ref.r
old = ref.old
assert p.FAMILY == ref.p.FAMILY


def scores(row, ids):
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


def shard(root, j, reference):
    data = (root / f"pivot-801/chain-{j}.json").read_bytes()
    obj = json.loads(data)
    tokens = json.loads((root / "pivot-readstage-tokens.json").read_bytes())
    ref = json.loads((root / f"pivot-706/prefix-{j}.json").read_bytes())
    check(
        obj["job"] == j
        and obj["artifact"] == p.bundle.SHA
        and obj["spec"]
        == p.spec()
        == json.loads((root / "pivot-readstage-inputs.json").read_bytes())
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
        [scores(a, np.array(p.labels(j, i))) for i, a in enumerate(obj["rows"])]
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
    prior = (root / f"pivot-791/chain-{j}.json").read_bytes()
    check(
        old.sha(prior) == reference["hashes"][j] and disk == reference["archive"],
        "prior measurements",
    )
    anchor = json.loads(prior)["rows"][0]
    saved = dict(zip(p.prior.ARMS, anchor["scores"], strict=True))
    aliases = {
        "native": "native",
        "clean": "m0",
        "1": "m48",
        "15": "m63",
        "7": "only.p2.1",
        "9": "rest.p2.1",
        "8": "drop.p2.1",
        "3": "mean.p2.1",
        "13": "remove.p2.1",
        "rot": "meanrot.1",
        "h2": "only.h2.1",
        "h3": "only.h3.1",
    }
    check(
        anchor["nativeHash"] == obj["rows"][0]["nativeHash"]
        and all(
            np.array_equal(y[0, p.ARMS.index(k)], saved[t]) for k, t in aliases.items()
        ),
        "extraction replay",
    )
    check(
        np.array_equal(y[:, p.ARMS.index("1")], y[:, p.ARMS.index("undo")]), "reverted"
    )
    dist = np.asarray([[z["distances"][site] for site in p.SITES] for z in obj["rows"]])
    check(
        dist.shape == (p.N, 6, 64, 6) and (dist >= 0).all() and np.isfinite(dist).all(),
        "hidden distances",
    )
    for i, site in enumerate(p.SITES):
        for index, rule in enumerate(p.RULES):
            same = dist[:, i, :, index + 1] == 0
            est = y[:, p.ARMS.index(site + "." + rule)]
            actual = y[:, p.ARMS.index("15")]
            check(
                np.array_equal(est[same], actual[same]),
                "equal states imply equal decisions",
            )
    return y[1:], old.sha(data), dist[1:]


def collect(root):
    reference = json.loads((root / "pivot-readbasis.json").read_bytes())
    jobs, hashes, fields = zip(
        *(shard(root, j, reference) for j in range(3)), strict=True
    )
    z = np.stack(jobs, axis=3).reshape(p.N - 1, len(p.ARMS), 192, 14)
    d = np.stack(fields, axis=3).reshape(p.N - 1, 6, 192, 6)
    end = len(p.PRIMARY) * p.COHORTS
    a = (
        z[:end]
        .reshape(4, 9, len(p.ARMS), 192, 14)
        .transpose(1, 2, 0, 3, 4)
        .reshape(9, len(p.ARMS), 768, 14)
    )
    b = d[:end].reshape(4, 9, 6, 192, 6).transpose(1, 2, 0, 3, 4).reshape(9, 6, 768, 6)
    return (
        a,
        b,
        z[end:],
        {"hashes": hashes, "archive": reference["archive"], "spec": p.spec()},
    )
