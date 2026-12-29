"""Audit full-vocabulary first-token decisions. Freeze one layer/span before replication."""

import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.cale import lab_plan, preflight, shelf_plan
from experiments.cale import pivot_plan as p
from experiments.cale.causal_stats import check

TASKS = p.NAMES[:3]


def read(path, hashes):
    hashes[path.parent.name + "/" + path.name] = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()
    return preflight.read(path)


def row(word, record):
    # Report strict single-token victories against the whole vocabulary.
    scores = np.asarray(record["letters"], float)
    v = np.asarray(record["values"], float)
    ids = np.asarray(record["top"])
    check(
        scores.shape == (8, 26)
        and v.shape == ids.shape == (8, 2)
        and ids.dtype.kind == "i"
        and np.all(ids >= 0)
        and np.isfinite(v).all()
        and np.isfinite(scores).all()
        and np.all(ids[:, 0] != ids[:, 1])
        and np.all(v[:, 0] >= v[:, 1]),
        "score shape",
    )
    rivals = scores.copy()
    for j in range(2):
        m = (ids[:, j] >= 32) & (ids[:, j] < 58)
        check(
            np.all(rivals.max(1) <= v[:, j])
            and np.array_equal(rivals[m, ids[m, j] - 32], v[m, j]),
            "vocab inconsistency",
        )
        rivals[m, ids[m, j] - 32] = -np.inf
    a, b = (p.ABC.index(k) for k in word[::3])
    first = np.tile([a, b], 4)
    second = np.tile([b, a], 4)
    strict = v[:, 0] > v[:, 1]
    top = ids[:, 0] - 32
    i = np.arange(8)

    def gap(key):
        return scores[i, key] - v[i, (top == key).astype(int)]

    return {
        k: x.reshape(4, 2)
        for k, x in {
            "native": (strict & (top == first)).astype(int),
            "other": (strict & (top == second)).astype(int),
            "gap": gap(first),
            "target_gap": gap(second),
            "swing": scores[i, second] - scores[i, first],
            "tie": (~strict).astype(int),
            "outside": ((top < 0) | (top >= 26)).astype(int),
            "leak": np.isin(top, [p.ABC.index(k) for k in p.DONOR]).astype(int),
        }.items()
    }


def array(items, records):
    rows = [row(w, r) for w, r in zip(items, records, strict=True)]
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def load(root):
    hashes = {}
    items = p.sample()[:24]
    data = {}
    tags = {*p.STEMS, *(f"{i}.{tag}" for i in p.LEVELS for tag in p.EDITS)}
    meta = None
    prefix = []
    for job in range(3):
        obj = read(root / "pivot-256" / f"pilot-{job}.json", hashes)
        meta = meta or obj["meta"]
        check(
            obj["meta"] == meta
            and obj["job"] == job
            and obj["items"] == items[job::3]
            and obj["rules"] == lab_plan.digest(p.RULES) == meta["rules"]
            and meta["items"] == lab_plan.digest(items)
            and meta["tokens"]
            == "59ef7c15a9766a35f89ff6355dc149d281d6c8755dd3cfd2603103c76fc5ce36"
            and obj["kit"] == shelf_plan.KIT
            and obj["restored_layers"] == 40,
            "wrong run",
        )
        s = obj["scores"]
        check(
            set(s) == tags
            and s["clean"] == s["reload"]
            and all(s["clean"] == s[f"{i}.rebuild"] for i in p.LEVELS),
            "arm set",
        )
        check(set(obj["prefix_error"]) == set(map(str, p.LEVELS)), "prefix coverage")
        prefix.append(obj["prefix_error"])
        for tag, vals in s.items():
            if tag not in data:
                data[tag] = [None] * 24
            check(len(vals) == 8, "shard")
            data[tag][job::3] = vals
    return {k: array(items, v) for k, v in data.items()}, hashes, prefix


def stats(data, task):
    return {
        k: (
            x[:, task].sum(0).tolist()
            if x.dtype.kind == "i"
            else x[:, task].mean(0).round(7).tolist()
        )
        for k, x in data.items()
    }


def evaluate(data):
    clean = data["clean"]
    scan = []
    for size, family, control in ((7, "span", "quiet"), (8, "cross", "decoy")):
        for i in p.LEVELS:
            zero = data[f"{i}.{control}"]
            results = {}
            for k, task in enumerate(TASKS):
                change = abs(zero["swing"][:, k] - clean["swing"][:, k])
                for j in (1, 2):
                    source = TASKS[(k + j) % 3]
                    v = data[f"{i}.{family}{j}"]
                    diff = v["swing"][:, k] - clean["swing"][:, k]
                    results[f"{source}-{task}"] = {
                        "score": float((diff - change).mean()),
                        "shift": diff.mean(0).tolist(),
                        "target": v["other"][:, k].sum(0).tolist(),
                        "held": v["native"][:, k].sum(0).tolist(),
                    }
            scan.append(
                {
                    "layer": i,
                    "size": size,
                    "min": min(results[t]["score"] for t in ("code-ko", "ko-code")),
                    "effects": results,
                }
            )
    return scan, max(scan, key=lambda r: (r["min"], -r["size"], -r["layer"]))


def main(root=p.ROOT):
    data, hashes, pre = load(Path(root))
    scan, best = evaluate(data)
    return {
        "hashes": hashes,
        "rules": lab_plan.digest(p.RULES),
        "prefix_error": pre,
        "scan": scan,
        "selected": best,
        "summary": {
            k: {task: stats(group, j) for j, task in enumerate(p.NAMES)}
            for k, group in data.items()
            if k != "reload" and not k.endswith(".rebuild")
        },
    }


if __name__ == "__main__":
    print(json.dumps(main(), allow_nan=False, indent=2))
