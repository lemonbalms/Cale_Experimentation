"""Match the independent lists, frozen ranking, projection blocks and donor controls."""

import json
import re

import numpy as np

from experiments.cale import pivot_estuary as p
from experiments.cale import pivot_tributary_audit as prior
from experiments.cale.causal_stats import check

TOKENS = (
    "38e6edfc1f166a07d72e858fa9d1b39fd348c28e375ce8dd832590b732f9f53a",
    "89587f81e591eedac17046b52ab4facead1cd57589132748a30002addcc77a86",
    "49254b003cbe4d46d1a88c7fd81be97b2f866b0ab63c9787e326deda3579b1e7",
)
sha = prior.rank.sha


def validate(row, i, j):
    active = i < p.HOLDOUT
    names = p.NAMES if active else ("native",)
    check(
        row["checked"] == len(names)
        and re.fullmatch("[a-f0-9]{64}", row["restored"])
        and set(row["geometry"]) == set(p.SOURCES if active else ())
        and all(set(row[r]) == set(names) for r in p.READS)
        and row["live"]["native"] == row["fixed"]["native"],
        "arms",
    )
    if active:
        check(
            all(row[r]["native"] == row[r]["homeP"] for r in p.READS), "positive anchor"
        )
        for name in p.SOURCES:
            v = np.asarray(row["geometry"][name])
            check(
                v.shape == (2, 9, 9)
                and np.isfinite(v).all()
                and np.allclose(v, v.transpose(0, 2, 1), rtol=0, atol=1e-10)
                and np.linalg.eigvalsh(v).min() >= -1e-7,
                "geometry",
            )
    y = np.array([row[r][k] for r in p.READS for k in names])
    check(
        y.shape == (2 * len(names), 64, 8)
        and np.isfinite(y).all()
        and (y[:, :, 4] >= y[:, :, 5]).all()
        and (y[:, :, 2] != y[:, :, 3]).all()
        and (y[:, :, 2:4] >= 0).all()
        and (y[:, :, 2:4] % 1 == 0).all(),
        "top two",
    )
    ids = [
        [ord(w[p.position(i)]) - 33 for pair in p.words(i)[j::3] for w in pair],
        [ord(c) - 33 for pair in p.rival(i)[j::3] for c in pair],
    ]
    for k, v in enumerate(ids):
        bound = np.where(y[:, :, 2] == v, y[:, :, 4], y[:, :, 5])
        listed = (y[:, :, 2] == v) | (y[:, :, 3] == v)
        check(
            (y[:, :, k] <= bound).all() and (y[:, :, k][listed] == bound[listed]).all(),
            "endpoint",
        )


def geometry(rows, z):
    out = {}
    for key in p.SOURCES:
        g = np.asarray([r["geometry"][key][z] for r in rows])
        power = g.diagonal(axis1=1, axis2=2)
        if not (power > 0).all():
            out[key] = {"matched": False}
            continue
        norms = np.sqrt(power)
        ratios = norms[:, 1:] / norms[:, :1]
        cos = g / (norms[:, :, None] * norms[:, None, :])
        opposite = cos[:, [1, 3, 5, 7], [2, 4, 6, 8]].max()
        rotated = abs(cos[:, 1:3, 5:]).max()
        if key == "home":
            check(np.allclose(cos[:, 0, 1], 1, atol=1e-9, rtol=0), "home identity")
        out[key] = {
            "min": float(ratios.min()),
            "max": float(ratios.max()),
            "opposite": float(opposite),
            "rotated": float(rotated),
            "alignment": float(cos[:, 0, 1].mean()),
            "matched": bool(
                ratios.min() >= 0.95
                and ratios.max() <= 1.05
                and opposite <= -0.95
                and rotated <= 0.05
            ),
        }
    return out


def load(root):
    old = json.loads((root / "pivot-tributary.json").read_bytes())
    prev = root / "pivot-638"
    order = prior.rank.selection(root)
    frozen = (prev / "selection.json").read_bytes()
    check(
        json.loads(frozen) == order
        and order["order"][:2] == list(p.HEADS)
        and old["hashes"]["selection.json"] == sha(frozen)
        and p.spec() == json.loads((root / "pivot-estuary-inputs.json").read_bytes()),
        "ranking",
    )
    folder = root / "pivot-643"
    hashes = {}
    jobs = []
    for j in range(3):
        raw = (prev / f"trace-{j}.json").read_bytes()
        check(sha(raw) == old["hashes"][f"trace-{j}.json"], "prior trace")
        ref = json.loads(raw)
        previous = (prev / f"prefix-{j}.json").read_bytes()
        check(sha(previous) == order["prefix"][j], "prior prefix")
        original = json.loads(previous)
        for key in ("prefix", "trace"):
            name = f"{key}-{j}.json"
            hashes[name] = sha((folder / name).read_bytes())
        pre, t = [
            json.loads((folder / f"{key}-{j}.json").read_bytes())
            for key in ("prefix", "trace")
        ]
        check(
            pre["job"] == t["job"] == j
            and pre["tokens"] == TOKENS[j]
            and pre["spec"] == t["spec"] == p.spec()
            and pre["ranking"] == t["selection"] == sha(frozen)
            and pre["projection"] == t["projection"] == order["projection"]
            and pre["permutation_layers"] == len(pre["fold"]) == 36
            and pre["undo_layers"] == 0
            and all(
                a == 112 and 0 <= c <= 112 and 238 - 64 * c <= b <= 238
                for a, b, c in pre["fold"]
            )
            and len(pre["rows"]) == len(set(pre["rows"])) == len(t["rows"]) == p.CELLS
            and all(re.fullmatch("[0-9a-f]{64}", v) for v in pre["rows"])
            and all(pre[k] == original[k] for k in ("source", "weights", "prior"))
            and t["prefix"] == hashes[f"prefix-{j}.json"]
            and t["permutation_layers"] == t["undo_layers"] == 5
            and all(
                t[k] == ref[k] for k in ("packs", "mixer", "vocabulary", "weights")
            ),
            "sealed trace",
        )
        prior.pack(t["packs"], order["order"])
        for i, row in enumerate(t["rows"]):
            validate(row, i, j)
        jobs.append(t["rows"])
    return jobs, {
        "hashes": hashes,
        "ranking": sha(frozen),
        "projection": order["projection"],
        "spec": p.spec(),
    }
