"""Draw the analytic path and the measured head intervention for every sealed pair."""

import hashlib
import json

import numpy as np

from experiments.cale import pivot_bilinear as p
from experiments.cale import pivot_corners_report as c
from experiments.cale import preflight
from experiments.cale.causal_stats import check


def geometry(inputs):
    """This path interpolates scalar inputs. No hidden model states are interpolated."""
    g, u, h, v = inputs[:, 0].T
    a, b = inputs[:, 1, :2].T
    slope = u * (a - g) + g * (b - u)
    cross = (a - g) * (b - u)
    other = a * b - g * u
    response = h * v - g * u
    between = ((g - h) * (a - h) < 0) & ((u - v) * (b - v) < 0)
    reverse = (other * response) < 0
    crossing = np.divide(-slope, cross, where=cross != 0, out=np.zeros_like(slope))
    inside = (crossing > 0) & (crossing < 1)
    return {
        "both_closer": int(between.sum()),
        "opposite": int(reverse.sum()),
        "together": int((between & reverse).sum()),
        "crossings": int(inside.sum()),
        "median": float(np.median(crossing[inside])) if inside.any() else None,
    }


def build(root=p.ROOT):
    report = preflight.read(root / "pivot-bilinear.json")
    audit = preflight.read(root / "pivot-perp.json")
    check(
        audit["hashes"]["pivot-bilinear.json"]
        == hashlib.sha256((root / "pivot-bilinear.json").read_bytes()).hexdigest()
        and audit["original"] == report["verdict"],
        "same-subject comparison",
    )
    check(report["spec"] == p.spec(), "confirmation")
    jobs = []
    for j in range(3):
        name = f"pivot-391/bilinear-{j}.json"
        path = root / name
        check(
            hashlib.sha256(path.read_bytes()).hexdigest() == report["hashes"][name],
            "raw trace",
        )
        jobs.append(preflight.read(path)["rows"])
    data = {}
    for i, label in enumerate(p.PANELS):
        rows = p.prev.reserve()[96 * i : 96 * (i + 1)]
        for k, frame in enumerate(p.prev.LABELS):
            key = label + "." + frame
            cell = report["cells"][key]
            rec = cell["factors"]["J"]["h5"]
            inputs = c.collect(jobs, rows, 4 * i + k)["h5"]["factors"]
            x = inputs[:, 0]
            peer = inputs[:, 1, :2]
            u = c.corners(x)
            rounded = np.column_stack(
                (u["original"], u["both"], c.bf16(peer[:, 0] * peer[:, 1]))
            )
            facts = cell["endings"]["J"]["outcomes"]
            scores = {
                tag: facts[tag]["lead_shift"]
                for tag in (
                    "h5",
                    "h5:insert.gate",
                    "h5:insert.up",
                    "h5:insert.both",
                    "h5:repair.gate",
                    "h5:repair.up",
                    "h5:repair.both",
                )
            }
            data[key] = {
                "items": [
                    [a[:-1], *v]
                    for (a, b), v in zip(
                        rows, np.column_stack((x, peer, rounded)).tolist(), strict=True
                    )
                ],
                "curve": geometry(inputs),
                "ratio": rec["ratio"],
                "scores": scores,
                "eligible": cell["eligible"],
                "n": facts["clean"]["wins"],
                "edits": {s: v["scores.lead"] for s, v in cell["edits"]["J"].items()},
                "verdict": cell.get("verdict"),
            }
    body = json.dumps(
        {
            "cells": data,
            "verdict": report["verdict"],
            "sensitivity": audit["sensitivity"],
        },
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    return (
        (root / "pivot-bilinear.html.in")
        .read_text()
        .replace("@@DATA@@", body.replace("<", r"\u003c"))
    )


if __name__ == "__main__":
    print(build(), end="")
