"""Check input, column pack, control dose, native order and vocabulary evidence."""

import json
import re

import numpy as np

from experiments.cale import pivot_chicory_report as previous
from experiments.cale import pivot_tributary as p
from experiments.cale import pivot_tributary_rank as rank
from experiments.cale.causal_stats import check

KEYS = tuple(f"{k}{a}" for k in p.SIZES for a in p.ACTIONS)


def pack(packs, order):
    check(
        len(packs) == 8
        and all(re.fullmatch("[0-9a-f]{64}", x) for x in packs.values()),
        "pack digests",
    )
    for k in p.SIZES:
        for suffix, ids in (("", order[:k]), ("Peer", order[k : 2 * k])):
            key = f"{k}{suffix}"
            columns = np.array(
                [256 * i + j for i in ids for j in range(256)], dtype="<i8"
            )
            check(
                key in packs and packs[key + "Cols"] == rank.sha(columns.tobytes()),
                "column identities",
            )


def validate(row, i, j):
    check(
        row["checked"] == len(p.NAMES)
        and re.fullmatch("[a-f0-9]{64}", row["restored"])
        and set(row["geometry"]) == set(KEYS)
        and all(set(row[k]) == set(p.NAMES) for k in p.READS)
        and row["live"]["native"] == row["fixed"]["native"],
        "readouts",
    )
    q = np.asarray(row["alignment"])
    check(
        q.shape == (2, 17)
        and np.isfinite(q).all()
        and (q[:, 16] > 0).all()
        and np.allclose(q[:, :16].sum(1), q[:, 16], atol=1e-9, rtol=1e-9),
        "heldout decomposition",
    )
    for name in KEYS:
        g = np.array(row["geometry"][name])
        check(
            g.shape == (2, 5, 5)
            and np.isfinite(g).all()
            and np.allclose(g, g.transpose(0, 2, 1), rtol=0, atol=1e-10)
            and np.linalg.eigvalsh(g).min() >= -1e-7,
            "geometry",
        )
    y = np.array([row[r][k] for r in p.READS for k in p.NAMES])
    check(
        y.shape == (2 * len(p.NAMES), 64, 8)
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


def load(root):
    folder = root / "pivot-638"
    sealed = (folder / "selection.json").read_bytes()
    chosen = json.loads(sealed)
    check(chosen == rank.selection(root), "reserved panel")
    prior = json.loads((root / "pivot-crossflow.json").read_bytes())
    frozen = chosen["projection"]
    hashes = {"selection.json": rank.sha(sealed)}
    workers = []
    packs = None
    for j in range(3):
        name = f"pivot-632/trace-{j}.json"
        ref = (root / name).read_bytes()
        check(rank.sha(ref) == prior["hashes"][name], "prior trace")
        ref = json.loads(ref)
        name = f"trace-{j}.json"
        raw = (folder / name).read_bytes()
        t = json.loads(raw)
        hashes[name] = rank.sha(raw)
        check(
            t["spec"] == p.spec()
            and t["job"] == j
            and t["prefix"] == chosen["prefix"][j]
            and t["selection"] == hashes["selection.json"]
            and t["projection"] == frozen
            and all(t[k] == ref[k] for k in ("mixer", "weights", "vocabulary"))
            and t["undo_layers"] == t["permutation_layers"] == 5
            and len(t["rows"]) == p.HOLDOUT,
            "model",
        )
        pack(t["packs"], chosen["order"])
        if packs is None:
            packs = t["packs"]
        check(t["packs"] == packs, "identical reloaded packs")
        for i, row in enumerate(t["rows"]):
            validate(row, i, j)
            check(
                np.allclose(
                    row["alignment"],
                    t["rows"][i ^ 1]["alignment"],
                    rtol=1e-10,
                    atol=1e-9,
                ),
                "opposite direction",
            )
        workers.append(t["rows"])
    return workers, {"selection": chosen, "hashes": hashes, "packs": packs}


def geometry(rows, z):
    rec = {}
    for k in KEYS:
        gram = np.array([r["geometry"][k][z] for r in rows])
        rec[k] = {}
        for key, indices in (("within", [0, 1, 2]), ("between", [0, 3, 4])):
            rec[k][key] = previous.geometry(gram[:, indices][:, :, indices])
    return rec


def original(y, i, z):
    check(y.shape == (96, 8), "original layout")
    margin = previous.metrics(y)[:, 2].reshape(4, 24)
    wins = (margin > 0).sum(1)
    valid = bool(wins.sum() >= 80 and wins.min() >= 17 and margin.mean(1).min() > 0)
    kinds = dict.fromkeys(("right", "tied", "rival", "other", "outside"), 0)
    for v, pair, labels in zip(y, p.words(i), p.rival(i), strict=True):
        letter = chr(int(v[2]) + 33)
        if v[4] == v[5]:
            answer = "tied"
        elif v[0] == v[4]:
            answer = "right"
        elif letter == labels[z]:
            answer = "rival"
        elif letter in pair[z]:
            answer = "other"
        else:
            answer = "outside"
        kinds[answer] += 1
    check(kinds["right"] == wins.sum(), "strict wins")
    return {
        "ok": valid,
        "outcomes": kinds,
        "quarters": wins.tolist(),
        "means": margin.mean(1).tolist(),
    }
