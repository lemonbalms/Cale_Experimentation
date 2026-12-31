"""Link each unrestricted residual exchange to the same frozen runner IDs."""

import json
import re
from functools import lru_cache

import numpy as np

from experiments.cale import pivot_fjord_verify as prior
from experiments.cale import pivot_waypoint as p
from experiments.cale.causal_stats import check

TOKENS = [
    [
        "05ef99a1c7b2f51f15b72612d2c35e0bb3d1d131941a1b11cbeb7cc0c8f6c87d",
        "263e192a04fa091e4953e858171b6c8e0c9104e861267f49d20b43bafda6959e",
        "f21b507e7ccf1666039d2f64c0e547231b8b3b86b86d825cf71d0cb2e70946f0",
    ],
    [
        "60cf1e2f3ba0a5b483d3ae5453cb47fdeb9b46b35d330587d69d1cfdf7ef24ce",
        "e11da669fc8460feaa07670822f8f4c92d417607b01329887e621eb0f806d623",
        "27997d7460fcae6430faba0060924a42bcff3fe7458ae6facad11fd8b14c00cf",
    ],
]
sha = prior.sha


def valid(s):
    return isinstance(s, str) and bool(re.fullmatch("[a-f0-9]{64}", s))


def labels(part, i, j):
    return np.array(
        [
            [ord(w[part.position(i)]) - 33, ord(r) - 33]
            for words, peers in zip(
                part.words(i)[j::3], part.rival(i)[j::3], strict=True
            )
            for w, r in zip(words, peers, strict=True)
        ]
    )


def scores(y, ids):
    check(
        y.ndim == 3
        and y.shape[1:] == (64, 8)
        and ids.shape == (64, 4)
        and np.isfinite(y).all()
        and (ids == ids.astype(int)).all()
        and (ids >= 0).all()
        and (ids < 10**6).all(),
        "shape and IDs",
    )
    index = y[:, :, 2:4]
    check(
        (index >= 0).all()
        and (index < 10**6).all()
        and (index == index.astype(int)).all()
        and (index[:, :, 0] != index[:, :, 1]).all()
        and (y[:, :, 4] >= y[:, :, 5]).all(),
        "top pair",
    )
    for j, c in enumerate((0, 1, 6, 7)):
        value = y[:, :, c]
        token = ids[:, j]
        best = index[:, :, 0] == token
        check(
            np.where(best, value == y[:, :, 4], value <= y[:, :, 5]).all()
            and ((index[:, :, 1] != token) | (value == y[:, :, 5])).all(),
            "vocabulary bound",
        )
        for k, b in enumerate((0, 1, 6, 7)[:j]):
            check(
                ((ids[:, k] != token) | (value == y[:, :, b])).all(), "same candidate"
            )


def direct(row, other, i, j, part):
    ids = np.array(row["ids"])
    y = np.asarray(row["scores"])
    check(
        y.shape == (1 + len(p.PATCHES), 64, 8)
        and ids.shape == (64, 4)
        and np.array_equal(ids[:, :2], labels(part, i, j))
        and np.array_equal(ids, np.asarray(other["ids"]))
        and np.array_equal(ids[:, 2 + i // 2 % 2], y[0, :, 3])
        and all(valid(row[k]) for k in ("nativeHash", "source", "operands"))
        and len(row["tied"]) == 64
        and all(type(x) is bool for x in row["tied"]),
        "direct pairing",
    )
    scores(y, ids)


@lru_cache(maxsize=2)
def design(part):
    return p.Shard(part).spec()


def prefix(root, part, j):
    folder = root / f"pivot-{702 + part.part}"
    buf = (folder / f"prefix-{j}.json").read_bytes()
    x = json.loads(buf)
    idx = root / "pivot-638"
    original = (idx / f"prefix-{j}.json").read_bytes()
    data = json.loads(original)
    frozen = (idx / "selection.json").read_bytes()
    sel = json.loads(frozen)
    check(
        sel == prior.prior.rank.selection(root)
        and sel["order"][:2] == list(p.HEADS)
        and sel["prefix"][j] == sha(original)
        and x["ranking"] == sha(frozen)
        and sel["projection"] == x["projection"]
        and x["spec"]
        == design(part.part)
        == json.loads((root / part.inputs).read_bytes())
        and x["job"] == j
        and x["tokens"] == TOKENS[part.part][j]
        and all(x[k] == data[k] for k in ("weights", "source", "prior"))
        and set(x["factors"]) == {"q_proj", "k_proj", "v_proj"}
        and all(valid(u) for u in x["factors"].values())
        and len(x["fold"]) == x["undo_layers"] == x["permutation_layers"] == 40
        and len(x["rows"]) == p.CELLS,
        "prefix identity",
    )
    for i, (calls, full, samples, fallback) in enumerate(x["fold"]):
        count = p.CELLS * (3 + (i >= 2) + sum(start <= i for start, _ in p.PATCHES))
        check(
            (calls, full, samples) == (count, 1, count - 1) and 0 <= fallback <= calls,
            "grid audit",
        )
    for i, row in enumerate(x["rows"]):
        direct(row, x["rows"][i ^ 2], i, j, part)
    for key in ("operands", "source"):
        check(len({row[key] for row in x["rows"]}) == p.CELLS, "distinct input seals")
    return x, sha(buf)
