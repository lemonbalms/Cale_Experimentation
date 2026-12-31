"""Check panel provenance and extract aligned, paired measurements only."""

import json
from hashlib import sha256
from types import SimpleNamespace

import numpy as np

from experiments.cale import pivot_pairgap as p
from experiments.cale import pivot_routesplit_verify as raw
from experiments.cale.causal_stats import check

PREVIOUS = tuple(k for k in p.ARMS if k in p.old.ARMS)
WITH_LOGITS = SimpleNamespace(ARMS=(*p.ARMS, "logits"))


def check_slots(y, active):
    check(active.shape == (64, 4, 8) and active.dtype.kind == "b", "rank edits")
    z = dict(zip(p.ARMS, y, strict=True))
    cnt = active.sum((1, 2))
    for k in ("term", "sumExit"):
        check(
            np.array_equal(z[k][cnt <= 1], z["member"][cnt <= 1]), "singleton identity"
        )
    for i, slot in enumerate(p.old.SLOTS):
        val = z["one." + slot]
        sel = active[:, i // 8, i % 8]
        check(np.array_equal(val[~sel], z["heads.weights"][~sel]), "null edit")
        check(
            np.array_equal(val[sel & (cnt == 1)], z["member"][sel & (cnt == 1)]),
            "only edit",
        )


def record(row, ids, prior=None):
    aug = {**row, "scores": [*row["scores"], row["additive"]]}
    scored = raw.scores(aug, ids, p=WITH_LOGITS)
    z = dict(zip(WITH_LOGITS.ARMS, scored, strict=True))
    a, b, c = (z[k] for k in p.CUTS[:3])
    idx = [0, 1, 2, 9, 10, 11, 12, 13]
    check(np.array_equal(z["logits"][:, idx], (b + c - a)[:, idx]), "additive ranking")
    dot = np.asarray(row["dot"])
    check(dot.shape == (len(p.ARMS), 64, 2) and np.isfinite(dot).all(), "two FP64 dots")
    dist = np.array([row["distance"][k] for k in p.SITES])
    check(
        dist.shape == (len(p.SITES), 64, 2)
        and np.isfinite(dist).all()
        and (dist >= 0).all(),
        "state distances",
    )
    active = np.asarray(row["changes"])
    check_slots(scored[:-1], active)
    if prior is not None:
        check(
            prior["nativeHash"] == row["nativeHash"]
            and prior["ids"] == row["ids"]
            and all(
                np.array_equal(z[k], prior["scores"][p.old.ARMS.index(k)])
                for k in PREVIOUS
            ),
            "same prior outputs",
        )
        routes = raw.routing(prior)
        terms = {
            k: v[..., 0].astype(int) for k, v in zip(raw.KEYS, routes, strict=True)
        }
        check(
            np.array_equal(
                active,
                np.stack(
                    [
                        ~(terms[k][..., None] == terms["heads"][:, None]).any(-1)
                        for k in p.old.TERMS
                    ],
                    axis=1,
                ),
            ),
            "same prior IDs",
        )
    return scored, dot, dist, active


def shard(root, fresh, job):
    src = (root / f"pivot-826/chain-{int(fresh)}-{job}.json").read_bytes()
    q = json.loads(src)
    data = (root / f"pivot-816/chain-{job}.json").read_bytes()
    ref = json.loads(data)
    token = json.loads((root / "pivot-pairgap-tokens.json").read_bytes())
    check(
        len(token) == 2
        and all(len(t) == 3 for t in token)
        and len({v for row in token for v in row}) == 6,
        "separate panels",
    )
    check(
        q["tokens"] == token[int(fresh)][job]
        and q["job"] == ref["job"] == job
        and q["fresh"] is fresh
        and q["spec"]
        == p.spec()
        == json.loads((root / "pivot-pairgap-inputs.json").read_bytes())
        and ref["spec"] == p.old.spec()
        and q["parent"] == sha256(data).hexdigest()
        and all(q[k] == ref[k] for k in ("source", "weights", "prior"))
        and q["artifact"] == p.old.bundle.SHA == ref["artifact"]
        and q["undo_layers"] == q["permutation_layers"] == len(q["fold"]) == 40
        and len(q["rows"]) == p.N
        and len(PREVIOUS) == 39,
        "model, source and panels",
    )
    for calls, (n, full, audits, fallback) in zip(p.CALLS, q["fold"], strict=True):
        check(n == calls == audits + 1 and full == 1 and 0 <= fallback <= n, "calls")
    rows = [
        record(
            row,
            np.array(p.labels(job, n, fresh)),
            None if fresh else ref["rows"][n + 1],
        )
        for n, row in enumerate(q["rows"])
    ]
    return tuple(np.stack(d) for d in zip(*rows, strict=True)), sha256(src).hexdigest()


def order(x, rank=False):
    # Inputs are job, row, [arm], batch, ... . Return role, stem, [arm], ... .
    if not rank:
        x = x.swapaxes(2, 3)
    tail = x.shape[3:]
    check(x.shape[:3] == (3, 36, 64), "batch layout")
    return (
        x.reshape(3, 4, 9, 64, *tail)
        .transpose(2, 1, 3, 0, *range(4, 4 + len(tail)))
        .reshape(9, 768, *tail)
    )


def collect(root, fresh):
    chunks, hashes = zip(*(shard(root, fresh, j) for j in range(3)), strict=True)
    z, dot, dist, active = [
        order(np.stack(v), i == 3) for i, v in enumerate(zip(*chunks, strict=True))
    ]
    check(
        z.shape == (9, 768, 49, 14)
        and dot.shape == (9, 768, 48, 2)
        and dist.shape == (9, 768, 7, 2)
        and active.shape == (9, 768, 4, 8),
        "panels",
    )
    return z, dot, dist, active, list(hashes)
