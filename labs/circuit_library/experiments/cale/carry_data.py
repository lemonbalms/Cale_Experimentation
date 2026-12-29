"""Reconstruct complete activation interventions with row and tensor checks."""

import json

import numpy as np

from experiments.cale import carry_plan as p
from experiments.cale import flank_baseline as baseline
from experiments.cale import lab_plan, preflight
from experiments.cale import tandem_report as t
from experiments.cale.causal_stats import check

LAYOUTS = t.LAYOUTS


def native():
    check(p.unique() == 8400, "history changed")
    return {k: baseline.confirm(k, p) for k in p.COHORTS}


def keys(region):
    return ["base"] + [
        f"{bg}.{arm}" + suffix
        for bg in p.BACKGROUNDS
        for arm in (p.ARMS if region else p.NEGATIVE)
        for suffix in ("", ".fixed")
    ]


def names(layout, key):
    check(layout in LAYOUTS, "layout")
    return (
        ("lock" if layout.startswith("lock") else "live")
        + "."
        + key
        + (".fixed" if layout.endswith("fixed") else "")
    )


def validate(scores, mode, region):
    check(np.isfinite(np.stack(list(scores.values()))).all(), "invalid scores")
    for layout in LAYOUTS:
        a = scores[names(layout, "A")]
        b = scores[names(layout, "both")]
        if mode == "aligned":
            check(np.array_equal(a, scores["base"]), "self edit")
        if not region:
            check(np.array_equal(a, b), "future exposure")
        else:
            check(
                np.array_equal(scores[names(layout, "rescue")], b)
                and np.array_equal(scores[names(layout, "revert")], a),
                "failed independent replay",
            )


def check_rotations(obj):
    length, cos = np.asarray(obj["length"]), np.asarray(obj["cos"])
    check(
        length.shape == (8, 2)
        and cos.shape == (2, 8, 2)
        and np.isfinite(length).all()
        and (length >= 0).all()
        and (abs(cos) <= 1 + 1e-9).all()
        and 0 <= obj["error"] <= 1e-9,
        "rotation mismatch",
    )
    return length


def summarize(traces):
    context = np.stack([check_rotations(v["context"]) for v in traces])
    out = {}
    for bg in p.BACKGROUNDS:
        entries = [v[bg] for v in traces]
        keep = np.stack([check_rotations(e["keep"]) for e in entries])
        block = np.stack([check_rotations(e["block"]) for e in entries])
        outside = np.asarray([e["outside"] for e in entries])
        check(
            np.array_equal(keep, block)
            and outside.shape == (32, 8)
            and (outside >= 0).all()
            and (outside <= 92).all(),
            "24 partition",
        )
        out[bg] = {
            "mean_distance": keep.mean((0, 1)).tolist(),
            "changed": int((outside > 0).sum()),
            "mean_outside": float(outside.mean()),
        }
    errors = [v["context"]["error"] for v in traces]
    errors.extend(
        v[bg][key]["error"]
        for v in traces
        for bg in p.BACKGROUNDS
        for key in ("keep", "block")
    )
    return {
        "distance": context.mean((0, 1)).tolist(),
        "max_error": max(errors),
        "post": out,
    }


def read_half(seed, mode):
    folder = p.ROOT / p.SEEDS[seed]
    rows = p.generate(seed)
    ref, hashes = baseline.reference(folder, p, rows)
    scores = [np.full((len(keys(i)), 48, 16, 4), np.nan) for i in range(2)]
    parts = []
    for job in range(3):
        data = preflight.read(folder / f"trial-{mode}-{job}.json")
        check(
            data["reference"] == hashes[job]
            and data["seed"] == seed
            and data["job"] == job
            and data["rules"] == p.SIGNED[seed]
            and data["keys"] == [keys(0), keys(1)]
            and data["mode"] == mode
            and data["elapsed"] >= 0,
            "wrong intervention",
        )
        indices = [
            i for i, r in enumerate(rows) if i % 8 == 0 and r["block"] % 3 == job
        ]
        check(len(indices) == len(data["records"]) == 64, "coverage")
        traces = []
        for i, rec in zip(indices, data["records"], strict=True):
            chunk = rows[i : i + 8]
            g = rows[i]["region"]
            check(
                rec["ids"] == [v["id"] for v in chunk] and rec["region"] == g,
                "wrong block",
            )
            a = np.asarray(rec["scores"])
            check(
                a.shape == (len(keys(g)), 8, 4)
                and np.array_equal(a[0], ref[i : i + 8]),
                "native replay",
            )
            scores[g][:, i // 32, i % 16 : i % 16 + 8] = a
            if g:
                traces.append(rec["trace"])
            else:
                check(rec["trace"] == {}, "negative trace")
        parts.append(
            {
                "reference": hashes[job],
                "trial": lab_plan.digest(data),
                "seconds": data["elapsed"],
                "checks": summarize(traces),
            }
        )
    for i, a in enumerate(scores):
        validate(dict(zip(keys(i), a, strict=True)), mode, i)
    return scores[1], rows, parts


def gather(group, mode):
    pieces = [read_half(seed, mode) for seed in p.COHORTS[group]]
    scores = np.concatenate([piece[0] for piece in pieces], axis=1)
    rows = [row for item in pieces for row in item[1]]
    y = tuple(a[:, 1] for a in baseline.labels(rows))
    check(
        len({v["id"] for v in rows}) == 3072
        and scores.shape == (81, 96, 16, 4)
        and np.array_equal(y[0], y[2]),
        "coverage",
    )
    return (
        dict(zip(keys(1), scores, strict=True)),
        y,
        [v for item in pieces for v in item[2]],
    )


if __name__ == "__main__":
    print(json.dumps(native(), indent=2, allow_nan=False))
