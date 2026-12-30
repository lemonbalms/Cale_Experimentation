"""Validate the held-out evidence and preserve counterfactual pair alignment."""

import hashlib
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from experiments.cale import pivot_alder as p
from experiments.cale import pivot_oak_data as d
from experiments.cale.causal_stats import check

intake = d.a.old.d.old.d.intake
GRIDS = {"frozen": 32, "recomputed": 9}


def compact(rows, n):
    x = d.numbers(rows, (n, 64, 12))
    a, b, high, low = np.moveaxis(x[..., 5:9], -1, 0)
    idx = x[..., 5:7]
    check(
        (a != b).all()
        and (high >= low).all()
        and (idx >= 0).all()
        and (idx != 34).all()
        and (idx == idx.astype(int)).all(),
        "non-C top two",
    )
    for j in (0, 1, 3):
        y = x[..., j]
        check(
            np.where(a == 32 + j, y == high, y <= low).all()
            and ((b != 32 + j) | (y == low)).all(),
            "non-C letter",
        )
    check((x[..., 4] <= high).all(), "first score")
    return x


def verify_endpoint(x, bank):
    baseline = np.asarray(bank["original"])
    check(np.array_equal(x[:, :5], baseline[:, :5]), "original endpoint")
    for j, k in [(2, "original"), *enumerate(p.EDITS, 9)]:
        if k not in bank:
            continue
        known = np.asarray(bank[k])
        values = np.sort(x[:, [7, 8, j]], axis=1)[:, ::-1]
        check(
            np.array_equal(x[:, j], known[:, 2])
            and np.array_equal(values[:, :2], known[:, 7:]),
            "decoder endpoint",
        )
        for r in (0, 1):
            strict = (values[:, 0] > values[:, 1]) & (
                (r == 0) | (values[:, 1] > values[:, 2])
            )
            expected = np.where(
                values[:, r] == x[:, j],
                34,
                np.where(values[:, r] == x[:, 7], x[:, 5], x[:, 6]),
            )
            check((expected[strict] == known[strict, 5 + r]).all(), "winner endpoint")


def validate(row, i):
    d.validate({k: v for k, v in row.items() if k != "factor"}, i)
    check(tuple(row["factor"]) == p.SOURCES, "factor treatments")
    base = None
    for key, states in row["factor"].items():
        check(tuple(states) == tuple(GRIDS), "grid inventory")
        cube, live = [compact(states[k], n) for k, n in GRIDS.items()]
        if base is None:
            base = cube[0]
        check(
            np.array_equal(cube[0], base)
            and np.array_equal(live[[0, 7]], cube[[0, 31]]),
            "grid endpoints",
        )
        verify_endpoint(cube[0], row["readout"][p.NATIVE]["native"])
        verify_endpoint(cube[31], row["readout"][key]["drop"])


def load(root, b):
    jobs, meta = intake.load(
        root, p.study(b), p.KEYS[b], 457 + b, validate if b == 0 else d.validate
    )
    weights, _, _ = p.old.old.old.old.selection(root)
    info = jobs[0][0]["calibration"]
    raw = (json.dumps(info, indent=2) + "\n").encode()
    check(
        hashlib.sha256(raw).hexdigest() == p.CAL and len(info["archive"]) == 3,
        "frozen calibration",
    )
    for j, h in enumerate(info["archive"]):
        source = f"pivot-449/aspen-{j}.json"
        raw = (root / source).read_bytes()
        check(
            hashlib.sha256(raw).hexdigest() == h
            and json.loads(raw)["tokens"] not in meta["tokens"],
            "prior inputs",
        )
        meta["hashes"][source] = h
    check(
        all(
            row["calibration"] == info and row["restored"] == weights
            for rows in jobs
            for row in rows
        ),
        "unchanged component",
    )
    return jobs, {
        **meta,
        "spec": p.spec(b),
        "geometry": d.geometry(info),
        "weights": weights,
        "calibration": info,
    }


def align(jobs, b, i):
    group = i // 8
    items = p.layout(b)[group * 96 : group * 96 + 96]
    panel = "AC" if b else p.PANELS[group]
    layout = SimpleNamespace(
        NATIVE=p.NATIVE,
        SOURCES=p.old.SOURCES,
        SWAPS=p.SWAPS,
        PANELS=(panel,),
        pairs=lambda: items,
        states=p.old.states,
        variants=p.old.variants,
    )
    with patch.object(d, "p", layout):
        f = d.align([rows[group * 8 : group * 8 + 8] for rows in jobs], i % 8)
    flip = [a[-1] != panel[0] for a, _ in items]
    start = np.array([ord(a[0]) - 33 for a, _ in items])

    def order(key, name):
        chunks = []
        for rows in jobs:
            z = np.asarray(rows[i]["factor"][key][name])
            chunks.append(z.transpose(1, 0, 2).reshape(32, 2, -1, 12))
        z = d.r.base.order(chunks)
        z[flip] = z[flip, ::-1]
        if not b and group == 2:
            check(
                (
                    z[..., 4]
                    == np.take_along_axis(z, (start - 32)[:, None, None, None], axis=3)[
                        ..., 0
                    ]
                ).all(),
                "B/D initial",
            )
        return z

    if not b:
        f["factor"] = {k: {name: order(k, name) for name in GRIDS} for k in p.SOURCES}
    return f


def pooled(frames):
    def stack(parts):
        if isinstance(parts[0], dict):
            return {k: stack([part[k] for part in parts]) for k in parts[0]}
        return np.concatenate(parts, axis=0)

    chunks = [f["eligibility"] for f in frames]
    inputs = {}
    for k in p.SWAPS:
        data = [f["input"][k] for f in frames]
        inputs[k] = {
            "group": {"matched": all(v["group"]["matched"] for v in data)},
            "chunks": data,
        }
    return {
        **{
            k: stack([f[k] for f in frames])
            for k in ("truth", "alt", "data", "values", "ok")
        },
        "input": inputs,
        "eligibility": {
            "eligible": all(c["eligible"] for c in chunks),
            "chunks": chunks,
        },
    }
