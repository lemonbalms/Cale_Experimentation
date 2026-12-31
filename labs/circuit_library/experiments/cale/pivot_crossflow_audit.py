"""Bind the three source files to their replays and audit the actual rotations."""

import hashlib
import json
import re

import numpy as np

from experiments.cale import pivot_chicory_report as old
from experiments.cale import pivot_crossflow as p
from experiments.cale.causal_stats import check

TOKENS = (
    "0184f58ebabcf31e6b62fda652342f0e46595edbe0a004abbd54e8a9ec25a5fa",
    "5c3225081de35fd6f9c112865ef0325e675242d740eb8a9f5e2d344a7b2edf62",
    "1ec42bbe9e60b677f6eac0f3eb18ebf1949360a2e8c8bdb97f796b78cc985026",
)
KINDS = old.KINDS


def validate(row, i, j):
    check(
        row["checked"] == len(p.NAMES)
        and re.fullmatch("[a-f0-9]{64}", row["restored"])
        and set(row["geometry"]) == set(KINDS)
        and all(len(v) == 2 for v in row["geometry"].values())
        and all(set(row[r]) == set(p.NAMES) for r in (*p.READS, "alpha"))
        and row["live"]["native"] == row["axis"]["native"],
        "design coverage",
    )
    a = np.array([row["alpha"][k] for k in p.NAMES])
    check(
        a.shape == (len(p.NAMES), 64) and np.isfinite(a).all() and not a[0].any(),
        "axis",
    )
    q = np.array([row["coupling"][str(k)] for k in p.old.HEADS])
    check(
        q.shape == (3, 64, 3)
        and np.isfinite(q).all()
        and (q[:, :, :2] >= 0).all()
        and (q[:, :, 2] ** 2 <= q[:, :, 0] * q[:, :, 1] + 1e-12).all(),
        "coupling",
    )
    for z in range(2):
        for kind, index in (("put", 0), ("hold", 0), ("cue", 1)):
            check(
                np.isclose(
                    row["geometry"][kind][z][0][0],
                    q[1, z::2, index].sum(),
                    rtol=1e-10,
                    atol=1e-12,
                ),
                "mediator energy",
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

    span = np.array(row["span"], dtype=float)
    check(
        span.shape == (64, 7, 2)
        and np.isfinite(span).all()
        and (span >= 0).all()
        and (span[:, :, 1] <= span[:, :, 0] * (1 + 1e-7)).all(),
        "projection span",
    )
    src = np.array(row["geometry"]["source"], dtype=float)
    check(
        src.shape == (2, 7, 7)
        and np.isfinite(src).all()
        and np.allclose(src, src.transpose(0, 2, 1), atol=1e-10, rtol=0)
        and np.linalg.eigvalsh(src).min() >= -1e-7
        and all(
            np.allclose(
                src[z].diagonal(), span[z::2, :, 0].sum(0), rtol=1e-9, atol=1e-10
            )
            for z in range(2)
        ),
        "rotation Gram",
    )


def transfer(rows, i):
    r = rows[i]
    check(set(r["errors"]) == set(p.CROSS), "translation keys")
    for which, name in enumerate(p.CROSS, 1):
        arr = np.asarray(r["errors"][name], float)
        donor = np.array(rows[i ^ (2 * which)]["coupling"]["22"])[:, 0]
        check(
            arr.shape == (64, 2)
            and np.isfinite(arr).all()
            and (arr >= 0).all()
            and np.allclose(arr[:, 0], donor, atol=1e-12, rtol=1e-10),
            "paired energy",
        )


def load(root):
    earlier = json.loads((root / "pivot-chicory.json").read_bytes())
    check(
        earlier["spec"] == p.old.spec()
        and json.loads((root / "pivot-crossflow-inputs.json").read_bytes()) == p.spec(),
        "plans",
    )
    hashes = {}
    jobs = []
    for j in range(3):

        def read(name):
            raw = (root / name).read_bytes()
            hashes[name] = hashlib.sha256(raw).hexdigest()
            return json.loads(raw)

        prefix, trace = [f"pivot-628/{tag}-{j}.json" for tag in ("prefix", "trace")]
        prior, ref = read(prefix), read(trace)
        check(
            all(hashes[k] == earlier["hashes"][k] for k in (prefix, trace))
            and ref["prefix"] == hashes[prefix],
            "prior",
        )
        name = f"pivot-632/prefix-{j}.json"
        a, b = read(name), read(f"pivot-632/trace-{j}.json")
        check(
            all(
                doc["spec"] == p.spec()
                and doc["job"] == j
                and len(doc["rows"]) == p.CELLS
                for doc in (a, b)
            ),
            "coverage",
        )
        check(
            a["tokens"] == TOKENS[j]
            and a["axis"] == p.AXIS
            and all(a[k] == prior[k] for k in ("weights", "axis", "source", "prior"))
            and len(set(a["rows"])) == p.CELLS
            and all(re.fullmatch("[a-f0-9]{64}", h) for h in a["rows"])
            and len(a["fold"]) == a["permutation_layers"] == 36
            and a["undo_layers"] == 0
            and all(
                n == 96 and 0 <= m <= 96 and 222 - 64 * m <= c <= 222
                for n, c, m in a["fold"]
            ),
            "prefix",
        )
        check(
            b["prefix"] == hashes[name]
            and b["permutation_layers"] == b["undo_layers"] == 4
            and all(
                b[k] == ref[k] for k in ("weights", "projection", "mixer", "vocabulary")
            ),
            "readout",
        )
        for i, row in enumerate(b["rows"]):
            validate(row, i, j)
            transfer(b["rows"], i)
        jobs.append(b["rows"])
    return jobs, hashes


def quality(jobs, i, z):
    g = np.array([job[i]["geometry"]["source"][z] for job in jobs])
    geo = {
        k: old.geometry([job[i]["geometry"][k][z] for job in jobs])
        for k in ("put", "hold", "cue")
    }
    for n, name in enumerate(p.ROTATIONS):
        cols = [0, 2 * n + 1, 2 * n + 2]
        geo[name] = old.geometry(g[:, cols][:, :, cols])
    power = g.diagonal(axis1=1, axis2=2)
    if (power > 0).all():
        c = abs(g[:, 1:5, 5:] / np.sqrt(power[:, 1:5, None] * power[:, None, 5:]))
        geo["jointMaxCos"] = float(c.max())
        geo["joint"]["matched"] &= bool(c.max() <= 0.05)
    else:
        geo["jointMaxCos"] = None
        geo["joint"]["matched"] = False
    ratio = {}
    for name in p.CROSS:
        energy = np.stack(
            [np.array(job[i]["errors"][name])[z::2].sum(0) for job in jobs]
        )
        ratio[name] = (
            float(np.sqrt((energy[:, 1] / energy[:, 0]).max()))
            if (energy[:, 0] > 0).all()
            else None
        )
    return geo, ratio
