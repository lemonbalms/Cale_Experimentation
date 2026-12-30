"""Enumerate every frozen combination, verify both endpoints, then rank only by 391 J losses."""

import json
from math import comb

import numpy as np

from experiments.cale import pivot_bilinear_report as prev
from experiments.cale import pivot_bypass as p
from experiments.cale import preflight
from experiments.cale.causal_stats import check

r = prev.r


def validate(row, old):
    check(set(row) == {k for k, _ in p.codes()}, "all 144 combinations")
    h = old["arms"]["h5"]
    for name, v in (
        ("0.0", old["arms"]["clean"]["scores"]),
        ("1.15", h["scores"]),
        ("0.15", h["local"]["repair.both"]),
        ("1.0", h["local"]["insert.both"]),
    ):
        check(row[name] == v, "pinned endpoints")
    for item in row.values():
        r.screen.validate(item)


def load(root):
    check(preflight.read(root / "pivot-bypass-inputs.json") == p.spec(), "survey")
    jobs = []
    hashes = {}
    ref = r.screen.raw.read(root / "pivot-bilinear.json", hashes)
    check(
        hashes.pop(root.name + "/pivot-bilinear.json")
        == "cf3ffdf15089fe402cf363e66f3b1042f470ee2e51817c8fc7deb620caca1e16",
        "fixed 391",
    )
    hashes["pivot-bilinear.json"] = (
        "cf3ffdf15089fe402cf363e66f3b1042f470ee2e51817c8fc7deb620caca1e16"
    )
    for j in range(3):
        filename = f"pivot-391/bilinear-{j}.json"
        old = r.screen.raw.read(root / filename, hashes)
        job = r.screen.raw.read(root / f"pivot-393/bypass-{j}.json", hashes)
        check(
            job["spec"] == p.spec()
            and job["job"] == j
            and job["prior"] == hashes[filename] == ref["hashes"][filename]
            and len(job["rows"]) == 8
            and all(
                job[k] == old[k]
                for k in (
                    "tokens",
                    "weights",
                    "source",
                    "permutation_layers",
                    "undo_layers",
                )
            ),
            "worker",
        )
        for row, prior in zip(job["rows"], old["rows"], strict=True):
            validate(row, prior)
        jobs.append(job["rows"])
    return jobs, hashes


def measurements(items, words, first, panel):
    """Restore stem order, followed by the J recipient and then its counterpart."""
    flip = [x[-1] != "J" for x, _ in words]

    def col(k):
        a = (
            np.array([row[k] for row in items])
            .reshape(3, 32, 2, -1)
            .transpose(1, 0, 2, 3)
            .reshape(96, 2, -1)
        )
        a[flip] = a[flip, ::-1]
        return a

    mate = ord(panel[1]) - 65
    target = np.array([[ord(x[0]) - 65] * 2 if first else [9, mate] for x, _ in words])
    letters = col("letters")
    top, v = col("top"), col("values")
    score = np.take_along_axis(letters, target[..., None], -1)[..., 0]
    lead = score - np.where(top[..., 0] == target + 32, v[..., 1], v[..., 0])
    check(
        np.array_equal(
            lead > 0, (top[..., 0] == target + 32) & (v[..., 0] > v[..., 1])
        ),
        "unique wins",
    )
    return {"lead": lead, "diff": letters[..., 9] - letters[..., mate]}


def indices(pin, j=None, background=0):
    if j is None:
        return [f"{pin}.{i}" for i in p.CODES]
    base = 15 * background
    other = base & ~(1 << j)
    return [
        f"{pin}.{other}",
        *(f"{pin}.{base}.{j}.{v}" for v in range(1, 15)),
        f"{pin}.{other | (1 << j)}",
    ]


def allocate(values):
    """Average marginal decreases over the 24 possible orders, retaining interactions."""
    check(len(values) == 16, "four players")
    joint = values[0] - values[15]
    singles = [values[0] - values[1 << j] for j in range(4)]
    restore = [values[15 ^ (1 << j)] - values[15] for j in range(4)]
    average = [
        sum(
            (values[m] - values[m | (1 << j)]) / (4 * comb(3, m.bit_count()))
            for m in range(16)
            if not m & (1 << j)
        )
        for j in range(4)
    ]
    check(
        np.allclose(sum(average), joint, atol=1e-10, rtol=1e-12), "loss reconstruction"
    )
    return joint, singles, restore, average


def cube(data, keys, names, side):
    out = {}
    for metric in ("lead", "diff"):
        scores = np.stack([data[k][metric][:, side] for k in keys])
        total, single, repair, average = allocate(scores)
        table = {}
        for j, k in enumerate(names):
            row = {
                "insert": float(single[j].mean()),
                "repair": float(repair[j].mean()),
                "average": float(average[j].mean()),
            }
            if metric == "lead":
                clean = scores[0] > 0
                altered = scores[15] > 0
                changed = scores[1 << j] > 0
                fixed = scores[15 ^ (1 << j)] > 0
                row.update(
                    lost=int((clean & ~changed).sum()),
                    gained=int((~clean & changed).sum()),
                    recovered=int((clean & ~altered & fixed).sum()),
                    repair_gains=int((~altered & fixed).sum()),
                    repair_losses=int((altered & ~fixed).sum()),
                )
            table[k] = row
        out[metric] = {
            "loss": float(total.mean()),
            "sum_single": float(sum(single).mean()),
            "interaction": float((total - sum(single)).mean()),
            "means": scores.mean(1).tolist(),
            "terms": table,
        }
        if metric == "lead":
            out["wins"] = (scores > 0).sum(1).tolist()
    return out


def endpoint(data, side):
    out = {}
    for pin in p.PINS:
        full = cube(data, indices(pin), p.WRITES, side)
        parts = {}
        for j in p.INDICES:
            view = {}
            for bg in p.PINS:
                sub = cube(data, indices(pin, j, bg), p.PARTS, side)
                for metric in ("lead", "diff"):
                    val = full[metric]["terms"][p.WRITES[j]][
                        "repair" if bg else "insert"
                    ]
                    check(abs(val - sub[metric]["loss"]) < 1e-10, "nested sum")
                view[str(bg)] = sub
            parts[p.WRITES[j]] = view
        out[str(pin)] = {"full": full, "parts": parts}
    return out


def select(cells, site=None):
    rows = []
    names = p.WRITES if site is None else p.PARTS
    for name in names:
        values = []
        for key, cell in cells.items():
            if key.endswith("_first"):
                continue
            for pin in ("0", "1"):
                rec = cell["J"][pin]
                for bg, mode in (("0", "insert"), ("1", "repair")):
                    data = rec["full"] if site is None else rec["parts"][site][bg]
                    values.extend(
                        data[m]["terms"][name][mode] for m in ("lead", "diff")
                    )
        rows.append(values)
    j = p.best(rows)
    return names[j], dict(zip(names, map(min, rows), strict=True))


def main(root=p.ROOT):
    jobs, hashes = load(root)
    cells = {}
    for i, panel in enumerate(p.PANELS):
        words = p.prev.prev.reserve()[i * 96 : (i + 1) * 96]
        for f, frame in enumerate(p.FRAMES):
            idx = 4 * i + f
            data = {
                k: measurements(
                    [job[idx][k] for job in jobs], words, frame.endswith("first"), panel
                )
                for k, _ in p.codes()
            }
            cells[panel + "." + frame] = {
                letter: endpoint(data, j) for j, letter in enumerate(panel)
            }
    chosen, ranking = select(cells)
    part, parts = select(cells, chosen) if chosen.startswith("mlp") else (None, {})
    return {
        "spec": p.spec(),
        "hashes": hashes,
        "selected": {"site": chosen, "part": part},
        "minimum": ranking,
        "component_minimum": parts,
        "cells": cells,
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
