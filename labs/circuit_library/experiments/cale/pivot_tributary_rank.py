"""Validate sealed prefix identities and choose candidate columns without outcome data."""

import hashlib
import json
import re

import numpy as np

from experiments.cale import full
from experiments.cale import pivot_tributary as p
from experiments.cale.causal_stats import check

TOKENS = [
    "3f3b4e78592fcb41ddfed3036d545a8231cde09f46e61fc36e58dddc8ca219d6",
    "bcd1a5f4bed5a94ca6001ef4e4b8bbdbbf631b17c73c92337fa78bc581ac34d5",
    "2877bed354e205f3d02c04b827e6cd616272dd039da53a2dde7b9cc64ce56785",
]


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def choose(measurements):
    x = np.asarray(measurements, dtype=np.float64)
    check(
        x.shape == (3, 2, 2, 17)
        and np.isfinite(x).all()
        and (x[:, :, :, -1] > 0).all()
        and np.allclose(x[:, :, :, :16].sum(-1), x[:, :, :, -1], rtol=1e-9, atol=1e-9),
        "conservation",
    )
    sums = x.sum(0).reshape(4, 17)
    score = sums[:, :16] / sums[:, -1:]
    floor = score.min(0)
    order = sorted(range(16), key=lambda i: (-floor[i], i))
    return {
        "order": order,
        "score": score.tolist(),
        "floor": floor.tolist(),
        "groups": {str(k): [order[:k], order[k : 2 * k]] for k in p.SIZES},
    }


def selection(root):
    before = json.loads((root / "pivot-crossflow.json").read_bytes())
    check(
        before["spec"] == p.old.spec()
        and p.spec() == json.loads((root / "pivot-tributary-inputs.json").read_bytes()),
        "design",
    )
    records = []
    hashes = []
    projections = set()
    for j in range(3):
        name = f"pivot-632/prefix-{j}.json"
        raw = (root / name).read_bytes()
        check(sha(raw) == before["hashes"][name], "previous")
        prev = json.loads(raw)
        raw = (root / f"pivot-638/prefix-{j}.json").read_bytes()
        hashes.append(sha(raw))
        doc = json.loads(raw)
        check(
            doc["spec"] == p.spec()
            and doc["job"] == j
            and doc["tokens"] == TOKENS[j]
            and all(doc[k] == prev[k] for k in ("source", "weights", "prior"))
            and len(doc["fold"]) == doc["permutation_layers"] == 36
            and doc["undo_layers"] == 0
            and all(
                a == 104 and 0 <= c <= 104 and 230 - 64 * c <= b <= 230
                for a, b, c in doc["fold"]
            )
            and len(doc["rows"]) == len(set(doc["rows"])) == p.CELLS
            and all(
                re.fullmatch("[a-f0-9]{64}", s)
                for s in [*doc["rows"], doc["projection"]]
            ),
            "prefix",
        )
        projections.add(doc["projection"])
        records.append(doc["discovery"])
    check(len(projections) == 1, "shared o_proj")
    return {
        **choose(records),
        "prefix": hashes,
        "projection": projections.pop(),
        "spec": p.spec(),
    }


if __name__ == "__main__":
    path = p.ROOT / "pivot-638/selection.json"
    check(not path.exists(), "precommitted order")
    doc = selection(p.ROOT)
    full.atomic(path, json.dumps(doc, allow_nan=False, sort_keys=True, indent=2) + "\n")
    print("ranked", doc["order"], doc["floor"], flush=True)
