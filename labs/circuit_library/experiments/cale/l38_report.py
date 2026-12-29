"""Validate per-batch L38 records and estimate paired, list-level effects."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.cale import injection_report as ir
from experiments.cale import l38_plan as p
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

ROOT = Path(__file__).parent
METRICS = ("score", "choice")
winner = ir.s.common.winner


def vector(data, low=0, high=np.inf):
    a = np.asarray(data, dtype=float)
    check(
        a.shape == (8,) and np.isfinite(a).all() and ((a >= low) & (a <= high)).all(),
        "diagnostic data",
    )
    return a


def positions(b, ids, loc, offset=0):
    batch = b["ids"]
    check(len(batch) == len(b["offsets"]) == 8, "batch")
    for i, name in enumerate(batch):
        check(name in ids and name not in loc, "duplicate")
        stem, mask = name.rsplit("-", 1)
        for idx, bit in enumerate((0, 1, 4, 5)):
            check(batch[i ^ idx] == f"{stem}-{int(mask) ^ bit}", "donor")
        j, n, lo, hi = b["offsets"][i]
        check(0 < j < lo and lo == n - 56 - offset and hi == n - 13 - offset, "offsets")
        loc[name] = [j, lo, hi, n]


def read(folder, m):
    seed = p.verify(m, folder)
    rows = p.generate(seed)
    records = {k: {} for k in p.names(m)}
    loc = {}
    hashes = []
    groups = {d: [] for d in p.groups(m)}
    scratch = []
    for j in range(3):
        d, ref = (preflight.read(folder / f"{t}-{j}.json") for t in ("run", "plain"))
        group = [r for r in rows if r["block"] % 3 == j]
        ids = {r["id"] for r in group}
        check(
            d["rules"] == ref["rules"] == m.SIGNED[seed]
            and d["rows"] == ref["rows"] == lab_plan.digest(group)
            and d["baseline"] == lab_plan.digest(ref),
            "records",
        )
        check(
            d["scores"].keys() == records.keys()
            and d["scores"]["base"] == d["scores"]["replay"] == ref["scores"]["base"],
            "replay",
        )
        hashes.append([d["baseline"], lab_plan.digest(d)])
        for k, v in d["scores"].items():
            check(
                v.keys() == ids and np.asarray(list(v.values())).shape == (128, 4),
                "missing logits",
            )
            records[k].update(v)
        for b in d["diagnostics"]:
            positions(b, ids, loc, getattr(m, "OFFSET", 0))
            check(b["groups"].keys() == groups.keys(), "groups")
            for name, g in b["groups"].items():
                check(set(g["controls"]) == set(m.TERMS), "edits")
                groups[name].append(g)
            q = b["scratch"]["39"]
            check(
                set(q) == set(records) - {"base"}
                and q["replay"] == 0
                and min(q.values()) >= 0,
                "prefix",
            )
            scratch.extend(q.values())
    check(
        lab_plan.digest([loc[r["id"]] for r in rows[::2]])
        == getattr(m, "SITE_HASH", p.SITES)
        and all(
            loc[a["id"]] == loc[b["id"]]
            for a, b in zip(rows[::2], rows[1::2], strict=True)
        ),
        "sites",
    )
    for name in groups:
        for k, src in m.RESTORE.items():
            check(
                records[name + "_" + k]
                == records["base" if src == "base" else name + "_" + src],
                "restore",
            )
    raw = {
        k: np.array([v[r["id"]] for r in rows], dtype=float).reshape(*ir.DIMS, 4)
        for k, v in records.items()
    }
    check(all(np.isfinite(v).all() for v in raw.values()), "logits")
    return (
        rows,
        raw,
        groups,
        {
            "hashes": hashes,
            "scratch_elements": sum(scratch),
            "scratch_calls": len(scratch),
            "with_scratch": int(np.count_nonzero(scratch)),
        },
    )


def geometry(groups):
    sizes = defaultdict(list)
    errors = []
    cos = []
    for g in groups:
        for key, meta in g["controls"].items():
            sizes[key].extend(vector(meta["size"]))
            for t in p.CONDS[1:]:
                errors.extend(vector(meta[t]["error"], 0, 1e-9))
                cos.extend(abs(vector(meta[t]["cos"], -1 - 1e-9, 1 + 1e-9)))
                vector(meta[t]["fixed"], 0, 1 + 1e-9)
    return {
        "mean_size": {k: float(np.mean(a)) for k, a in sizes.items()},
        "zero": {k: a.count(0) for k, a in sizes.items()},
        "max_null_error": float(max(errors)),
        "mean_null_abs_cos": float(np.mean(cos)),
    }


def grade(a):
    check(a.shape[:3] == ir.DIMS, "unit is list")
    flat = a.reshape(48, -1)
    panels = np.stack([v.mean(0) for v in np.split(flat, 2)]).round(10)
    # Keep every cell and every paired control separate.
    lo, hi = np.quantile(
        ir.s.common.weights() @ flat, [0.025 / 512, 1 - 0.025 / 512], axis=0
    ).round(10)
    return {
        "mean": float(a.reshape(*ir.DIMS, -1)[..., 0].mean()),
        "lower": float(lo.min()),
        "worst": int(lo.argmin()),
        "pass": bool((lo > 0).all() and (panels > 0).all()),
        "bounds": np.stack([lo, flat.mean(0), hi], -1).round(10).tolist(),
        "panels": panels.tolist(),
    }


def counts(f):
    tracked = f["base"]["tracked"]
    initial = tracked.sum(0)
    pairs = {
        d: int((tracked & tracked[..., np.arange(4) ^ j]).sum(0).min())
        for d, j in p.DONORS.items()
    }
    native = {metric: grade(f["base"][metric]) for metric in METRICS}
    native.update(
        {
            "min_matched": int(initial.min()),
            "paired": pairs,
            "eligible": bool(
                initial.min() >= 36
                and min(pairs.values()) >= 32
                and all(v["pass"] for v in native.values())
            ),
        }
    )
    hits = {}
    for key, v in f.items():
        held = tracked & v["tracked"]
        hits[key] = {
            "n": int(tracked.sum()),
            "flip": int((tracked & (v["choice"] == -1)).sum()),
            "held": int(held.sum()),
            "min_hold": float((held.sum(0) / np.maximum(initial, 1)).min()),
            "correct": v["truth"].reshape(48, 2, 2, 2).sum((0, 1, 2)).tolist(),
            "ties": int(v["ties"].sum()),
            "gap": float(v["gap"].mean()),
        }
    return native, hits


def effects(m, f, d, metric):
    anchors = getattr(m, "ANCHORS", {})

    def baseline(k):
        return f[d + "_" + anchors[k] if k in anchors else "base"][metric]

    check(
        all(anchors.get(i) == anchors.get(j) for i, j in m.PAIRS.values()),
        "mixed anchors",
    )
    diffs = {
        k: np.stack(
            [baseline(k) - f[d + "_" + k + t][metric] for t in p.CONDS], axis=-1
        )
        for k in m.TERMS
    }
    for k in getattr(m, "CUTS", ()):
        check(k in anchors, "missing cut anchor")
        diffs[k] = -diffs[k]
    diffs.update({k: diffs[i] - diffs[j] for k, (i, j) in m.PAIRS.items()})
    return {
        k: grade(np.concatenate((z[..., :1], z[..., :1] - np.abs(z[..., 1:])), axis=-1))
        for k, z in diffs.items()
    }


def analyze(m, seed, detail):
    rows, raw, groups, info = read(ROOT / m.SEEDS[seed], m)
    f = ir.features(rows, raw)
    native, hits = counts(f)
    out = {
        "seed": seed,
        "rules": m.SIGNED[seed],
        **info,
        "native": native,
        "counts": hits,
    }
    for d in p.DONORS:
        obj = {"geometry": geometry(groups[d])}
        if d != "same":
            for metric in METRICS:
                obj[metric] = effects(m, f, d, metric)
            obj["passed"] = [
                k for k in obj["score"] if all(obj[t][k]["pass"] for t in METRICS)
            ]
        obj.update(detail(d, rows, raw, groups[d]))
        out[d] = obj
    return out


def combine(m, detail):
    trials = [analyze(m, seed, detail) for seed in m.SEEDS]
    return {
        "lists": p.history(m),
        "eligible": all(t["native"]["eligible"] for t in trials),
        "retained": [
            k
            for k in m.TERMS
            if all(t["counts"]["same_" + k]["min_hold"] >= 0.9 for t in trials)
        ],
        "positive": {
            d: [
                k
                for k in (*m.TERMS, *m.PAIRS)
                if all(k in t[d]["passed"] for t in trials)
            ]
            for d in ("suffix", "display")
        },
        "trials": trials,
    }
