"""Bind both replays to the same prompts, model, competitors and raw scores."""

import json
from functools import lru_cache

import numpy as np

from experiments.cale import pivot_neighbor as p
from experiments.cale import pivot_waypoint_verify as old
from experiments.cale.causal_stats import check

TOKENS = [
    [
        "de4f40dedde0570b97873ce7dd86cf56ca4cbc560fd298ba3c9d46f4a886126e",
        "17d8a523362e83cfdb3c2d8d17b3757656e116f5b4293325489d665169929073",
        "9170f5a62e260b55c6da5f93cdba8502313ec407403b086b1a474e901e27ca32",
    ],
    [
        "13704b09e9c9e5afd997dd440b92b0e70b9dc300a5ec644f23a69ff4d8c1ade0",
        "d19d69d160b63f57696d76a666e1d1aac0f964a601537515bfee58756575dade",
        "78831639cee5d48cd51411d430d7f95122367845b31e275c8bfc359be6fb0088",
    ],
]


def labels(part, i, job):
    return np.array(
        [
            [ord(w[part.position(i)]) - 33, ord(w[4 if i % 2 else 1]) - 33, ord(r) - 33]
            for ws, ends in zip(
                part.words(i)[job::3], part.rival(i)[job::3], strict=True
            )
            for w, r in zip(ws, ends, strict=True)
        ]
    )


def scores(y, ids, arms):
    check(
        y.shape == (len(arms), 64, 9) and ids.shape == (64, 3) and np.isfinite(y).all(),
        "shape",
    )
    a, b, c, best, second, top, nxt, above, equal = np.moveaxis(y, -1, 0)
    integers = y[..., [3, 4, 7, 8]]
    check(
        (integers >= 0).all()
        and (integers < 10**6).all()
        and (integers == integers.astype(int)).all()
        and (equal >= 1).all()
        and (top >= nxt).all()
        and (best != second).all()
        and ((above == 0) == (a == top)).all()
        and ((above == 1) == ((a == nxt) & (top > nxt))).all()
        and ((a != top) | ((equal == 1) == (top > nxt))).all()
        and (above >= ((b > a).astype(int) + (c > a))).all()
        and (equal >= 1 + (b == a).astype(int) + (c == a)).all(),
        "target rank",
    )
    for k in range(3):
        v = y[..., k]
        check(
            np.where(best == ids[:, k], v == top, v <= nxt).all()
            and ((second != ids[:, k]) | (v == nxt)).all(),
            "competitor",
        )


@lru_cache(maxsize=2)
def spec(index):
    return p.Shard(index).spec()


def prefix(root, part, job):
    folder = root / f"pivot-{706 + part.part}"
    raw = (folder / f"prefix-{job}.json").read_bytes()
    x = json.loads(raw)
    prev = (root / f"pivot-638/prefix-{job}.json").read_bytes()
    data = json.loads(prev)
    frozen = (root / "pivot-638/selection.json").read_bytes()
    sel = json.loads(frozen)
    check(
        sel == old.prior.prior.rank.selection(root)
        and sel["prefix"][job] == old.sha(prev)
        and sel["projection"] == x["projection"]
        and x["ranking"] == old.sha(frozen)
        and x["job"] == job
        and x["tokens"] == TOKENS[part.part][job]
        and x["spec"]
        == spec(part.part)
        == json.loads((root / part.inputs).read_bytes())
        and all(x[k] == data[k] for k in ("weights", "prior", "source"))
        and set(x["factors"]) == {"q_proj", "k_proj", "v_proj"}
        and all(old.valid(u) for u in x["factors"].values())
        and len(x["fold"]) == x["permutation_layers"] == x["undo_layers"] == 40
        and len(x["rows"]) == p.CELLS,
        "input identity",
    )
    for i, (calls, full, sampled, fallback) in enumerate(x["fold"]):
        count = p.CELLS * (3 + 7 * (i >= 34))
        check(
            (calls, full, sampled) == (count, 1, count - 1) and 0 <= fallback <= calls,
            "prefix checks",
        )
    for i, row in enumerate(x["rows"]):
        ids = labels(part, i, job)
        check(
            old.valid(row["nativeHash"])
            and old.valid(row["source"])
            and ids.tolist() == row["ids"],
            "row binding",
        )
        scores(np.asarray(row["scores"]), ids, p.DIRECT)
    return x, old.sha(raw)


def audit_routes(y):
    for side in ("only", "closed"):
        for u, v in (("read34", "last34"), ("read35", "final.all")):
            check(
                np.array_equal(
                    y[p.PATHS.index(u + "." + side)], y[p.PATHS.index(v + "." + side)]
                ),
                "equivalent edges",
            )


def rivals(ref, peer):
    """One strongest non-target per original wording, including original errors."""
    top = np.stack([np.asarray(r["scores"][0])[:, 3:5] for r in (ref, peer)], 1)
    target = np.asarray(ref["ids"])[:, :1]
    return np.where(top[..., 0] == target, top[..., 1], top[..., 0]).astype(int)


def check_extra(row, y, expected, fixed):
    ids = np.array(row["extraIds"])
    v = np.array(row["competitors"])
    check(
        ids.shape == (64, 8)
        and np.array_equal(ids, expected)
        and v.shape == (len(p.PATHS), 64, 8)
        and np.isfinite(v).all(),
        "exploratory layout",
    )
    audit_routes(v)
    for i in range(8):
        k = ids[:, i]
        z = v[..., i]
        check(
            np.where(y[..., 3] == k, z == y[..., 5], z <= y[..., 6]).all()
            and ((y[..., 4] != k) | (z == y[..., 6])).all(),
            "competitor rank",
        )
        for j in range(i):
            check(((k != ids[:, j]) | (z == v[..., j])).all(), "repeat competitor")
        for j in range(3):
            check(((k != fixed[:, j]) | (z == y[..., j])).all(), "fixed competitor")
    check(
        np.array_equal(
            v[0, :, 6], np.where(y[0, :, 3] == fixed[:, 0], y[0, :, 6], y[0, :, 5])
        ),
        "native rival",
    )


def trace(root, part, job, x, seal):
    folder = root / f"pivot-{706 + part.part}"
    raw = (folder / f"trace-{job}.json").read_bytes()
    data = json.loads(raw)
    check(
        data["prefix"] == seal
        and data["job"] == job
        and all(data[k] == x[k] for k in ("spec", "tokens", "projection", "factors"))
        and len(data["rows"]) == 24
        and len(data["fold"]) == 6,
        "trace binding",
    )
    for layer, (calls, full, samples, fallback) in enumerate(data["fold"], 34):
        count = p.CELLS * (
            4 + 2 * sum(i <= layer and k != f"last{layer}" for k, i in p.CUTS.items())
        )
        check(
            (calls, full, samples) == (count, 1, count - 1) and 0 <= fallback <= count,
            "suffix checks",
        )
    for i, (r, reference) in enumerate(zip(data["rows"], x["rows"], strict=True)):
        y = np.asarray(r["scores"])
        scores(y, np.asarray(reference["ids"]), p.PATHS)
        check(
            r["nativeHash"] == reference["nativeHash"]
            and np.array_equal(
                y[:2], np.asarray(reference["scores"])[[0, p.DIRECT.index("late")]]
            ),
            "suffix replay",
        )
        audit_routes(y)
        letters = np.array(
            [
                [ord(c) - 33 for c in word]
                for pair in part.words(i)[job::3]
                for word in pair
            ]
        )
        extra = np.column_stack((letters, rivals(reference, x["rows"][i ^ 2])))
        check_extra(r, y, extra, np.array(reference["ids"]))
    return data, old.sha(raw)
