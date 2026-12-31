"""Verify all corners, matched control geometry and privately reloaded projection rows."""

import json
import re

import numpy as np

from experiments.cale import pivot_fjord as p
from experiments.cale import pivot_tributary_audit as prior
from experiments.cale.causal_stats import check

TOKENS = (
    "33027367fdf78338d9f5914cd77f89bcf28324d34c202b7ef81f3c7803f8c206",
    "0026ef23e826fc52fb26f5cda3fc613c8d472fb6b60ab02fc63a36bc57c21d30",
    "e318b95bb2dda853447b7543e2e4ab33c29f52749ade6ce44e3ce430d5bc6db8",
)
sha = prior.rank.sha


def validate(row, i, j):
    names = p.NAMES
    check(
        row["checked"] == len(names)
        and re.fullmatch("[a-f0-9]{64}", row["restored"])
        and set(row["geometry"]) == set(p.ACTIONS)
        and all(set(row[r]) == set(names) for r in p.READS)
        and row["live"]["native"] == row["fixed"]["native"],
        "arms",
    )
    for action in p.ACTIONS:
        pairs = row["geometry"][action]
        v = np.array([d["gram"] for d in pairs])
        check(
            all(type(d["missing"]) is int and 0 <= d["missing"] <= 32 for d in pairs)
            and v.shape == (2, 6, 6)
            and np.isfinite(v).all()
            and np.allclose(v, v.transpose(0, 2, 1), rtol=0, atol=1e-10)
            and np.linalg.eigvalsh(v).min() >= -1e-7,
            "geometry",
        )
    check_scores(row, i, j, p)


def check_scores(row, i, j, design):
    p = design
    names = p.row_names(i) if hasattr(p, "row_names") else p.NAMES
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
    data = {}
    for k in p.ACTIONS:
        cells = [r["geometry"][k][z] for r in rows]
        grams = np.array([c["gram"] for c in cells])
        missing = sum(c["missing"] for c in cells)
        ctrl = {}
        for key, ix in (("within", [0, 1, 2]), ("between", [0, 3, 4])):
            ctrl[key] = prior.previous.geometry(grams[:, ix][:, :, ix])
        power = grams.diagonal(axis1=1, axis2=2)
        ok = False
        if (power[:, 0] > 0).all():
            ratio = np.sqrt(power[:, 5] / power[:, 0])
            ok = bool(missing == 0 and ratio.min() >= 0.95 and ratio.max() <= 1.05)
            ctrl["range"] = [float(ratio.min()), float(ratio.max())]
        ctrl.update(peer=ok, missing=missing)
        data[k] = ctrl
    return data


def load(
    root,
    *,
    design=p,
    inputs="pivot-fjord-inputs.json",
    tokens=TOKENS,
    validate_row=validate,
):
    p = design
    old = json.loads((root / "pivot-tributary.json").read_bytes())
    prev = root / "pivot-638"
    order = prior.rank.selection(root)
    frozen = (prev / "selection.json").read_bytes()
    check(
        json.loads(frozen) == order
        and order["order"][:2] == list(p.HEADS)
        and old["hashes"]["selection.json"] == sha(frozen)
        and p.spec() == json.loads((root / inputs).read_bytes()),
        "ranking",
    )
    folder = root / f"pivot-{p.PLAN['study']}"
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
        # Original and rolled prompts, with one extra audited prefix per layer.
        runs = 2 * p.CELLS
        check(
            pre["job"] == t["job"] == j
            and pre["tokens"] == tokens[j]
            and pre["spec"] == t["spec"] == p.spec()
            and pre["ranking"] == t["selection"] == sha(frozen)
            and pre["projection"] == t["projection"] == order["projection"]
            and pre["permutation_layers"] == len(pre["fold"]) == 36
            and pre["undo_layers"] == 0
            and all(
                a == runs and 0 <= c <= runs and runs + 126 - 64 * c <= b <= runs + 126
                for a, b, c in pre["fold"]
            )
            and len(pre["rows"]) == len(set(pre["rows"])) == len(t["rows"]) == p.CELLS
            and all(re.fullmatch("[0-9a-f]{64}", v) for v in pre["rows"])
            and all(pre[k] == original[k] for k in ("source", "weights", "prior"))
            and t["prefix"] == hashes[f"prefix-{j}.json"]
            and t["permutation_layers"] == t["undo_layers"] == 5
            and all(t[k] == ref[k] for k in ("mixer", "vocabulary", "weights")),
            "sealed trace",
        )
        check(
            set(t["packs"]) == {"7Q", "7G", "6Q", "6G"}
            and t["factors"] == pre["factors"]
            and set(t["factors"]) == {"q_proj", "k_proj", "v_proj"}
            and all(
                re.fullmatch("[0-9a-f]{64}", v)
                for v in (*t["packs"].values(), *t["factors"].values())
            ),
            "packed factors",
        )
        if not j:
            packs = t["packs"]
            factors = t["factors"]
        check(packs == t["packs"] and factors == t["factors"], "replicated weights")
        for i, row in enumerate(t["rows"]):
            validate_row(row, i, j)
        jobs.append(t["rows"])
    return jobs, {
        "hashes": hashes,
        "ranking": sha(frozen),
        "projection": order["projection"],
        "spec": p.spec(),
        "packs": packs,
        "factors": factors,
    }
