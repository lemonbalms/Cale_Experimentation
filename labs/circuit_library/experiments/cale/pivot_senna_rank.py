"""Rank writers from the discovery blocks without opening terminal states or scores."""

import hashlib
import json
import re

import numpy as np

from experiments.cale import full
from experiments.cale import pivot_senna as p
from experiments.cale.causal_stats import check

N = len(p.WRITES)
TOKENS = (
    "daf9e96dbcaab2d075a785498a616812f0f73045db76edc2ee9098f752cd8f2d",
    "f0c1c00ce336c081c3720fc9e152d14b176e4ac0bf04b3583924dd13b670d226",
    "0e7009fdaaf8ffae521b506a816302abd16aaa73cc9444c89878c7fa68b34172",
)


def validate(data, j, ref):
    check(
        data["job"] == j
        and data["spec"] == p.spec()
        and data["tokens"] == TOKENS[j]
        and data["axis"] == p.AXIS
        and all(data[k] == ref[k] for k in ("source", "prior", "weights", "axis")),
        "identity",
    )
    check(
        len(data["rows"]) == 24
        and len(data["fold"]) == data["permutation_layers"] == 40
        and data["undo_layers"] == 0
        and all(
            a == 48 and 0 <= c <= 48 and 174 - 64 * c <= b <= 174
            for a, b, c in data["fold"]
        ),
        "coverage",
    )
    for name in ("sealed", "logits"):
        ids = {r[name] for r in data["rows"]}
        check(
            len(ids) == 24 and all(re.fullmatch("[0-9a-f]{64}", x) for x in ids),
            "seals",
        )
    x = np.asarray([r["alpha"] for r in data["rows"]], dtype=float)
    check(
        x.shape == (24, 3 * N + 2, 64)
        and np.isfinite(x).all()
        and not x[:, -2].any()
        and np.array_equal(x[:, -1], x[:, -3])
        and np.array_equal(x[:, 0], x[:, 2 * N]),
        "endpoints",
    )
    return x


def read(root):
    spec = json.loads((root / "pivot-senna-inputs.json").read_bytes())
    check(spec == p.spec(), "design")
    prior = json.loads((root / "pivot-rooibos.json").read_bytes())
    check(prior["spec"] == p.old.spec(), "prior")
    arrays = []
    hashes = []
    for j in range(3):
        name = f"pivot-621/prefix-{j}.json"
        ref = (root / name).read_bytes()
        check(hashlib.sha256(ref).hexdigest() == prior["hashes"][name], "model")
        raw = (root / f"pivot-625/prefix-{j}.json").read_bytes()
        hashes.append(hashlib.sha256(raw).hexdigest())
        arrays.append(validate(json.loads(raw), j, json.loads(ref)))
    # worker j took stems j::3. Restore original order before quarter tests.
    grid = np.stack(arrays, axis=-1).reshape(24, 3 * N + 2, 32, 2, 3)
    return grid.transpose(0, 3, 1, 2, 4).reshape(24, 2, 3 * N + 2, 96), hashes


def ratios(a):
    check(a.shape[-2:] == (3 * N + 2, 96) and np.isfinite(a).all(), "dimensions")
    x = a[..., -1:, :]
    power = np.square(x).sum(-1)
    check((power > 0).all(), "zero parent")
    v = np.sum(a[..., : 3 * N, :] * x, -1) / power
    return np.stack((v[..., :N], 1 - v[..., N : 2 * N], v[..., 2 * N :]), -2)


def selection(grid):
    check(grid.shape == (24, 2, 3 * N + 2, 96), "grid")
    data = ratios(grid[[0, 1, 6, 7]])[:, :, :2]
    floor = data.min(axis=(0, 1, 2))
    ranking = sorted(range(N), key=lambda k: -floor[k])
    return {
        "winner": p.WRITES[ranking[0]],
        "ranking": [[p.WRITES[k], float(floor[k])] for k in ranking],
    }


def choose(root=p.ROOT):
    grid, hashes = read(root)
    return {"spec": p.spec(), "prefix": hashes, **selection(grid)}


if __name__ == "__main__":
    doc = choose()
    path = p.ROOT / "pivot-625/selection.json"
    check(not path.exists(), "fresh ranking")
    full.atomic(path, json.dumps(doc, allow_nan=False, indent=2) + "\n")
    print(doc["ranking"][:5])
