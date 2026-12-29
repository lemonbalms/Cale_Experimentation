"""Join paired potential outcomes without conditioning on correctness."""

import numpy as np

from experiments.cale import flank_baseline as b
from experiments.cale import flank_plan as p
from experiments.cale import tandem_data as data
from experiments.cale import tandem_report as t
from experiments.cale.causal_stats import check


def gather(group, cut):
    runs = [data.half(seed, cut, spec=p) for seed in p.COHORTS[group]]
    rows = [r for run in runs for r in run[0]]
    check(len({a["id"] for a in rows}) == len(rows) == 3072, "list coverage")
    y = b.labels(rows)
    pred = p.predictions(rows)
    for key, v in zip(("target", "rival", "gold"), y, strict=True):
        check(v.ravel().tolist() == pred[key], "changed aligned label")
    vals = np.concatenate([a[1] for a in runs], axis=1).reshape(-1, *t.r.DIMS, 4)
    x = dict(zip(data.score_keys(p), vals, strict=True))
    gaps = np.full((96, 2, 16, 3, 2), np.nan)
    meta = []
    for half, (_, _, parts) in enumerate(runs):
        for job, part in enumerate(parts):
            gap = np.array([[a[k] for k in p.SITES] for a in part.pop("gap")])
            check(gap.shape == (64, 3, 8, 2), "gap shape")
            ix = 48 * half + np.arange(job, 48, 3)
            gaps[ix] = gap.transpose(0, 2, 1, 3).reshape(16, 2, 16, 3, 2)
            meta.append(part)
    check(np.isfinite(gaps).all() and (gaps >= 0).all(), "source distances")
    check(np.array_equal(gaps[..., 2, 0], gaps[..., :2, 0].max(-1)), "site union")
    check(
        np.array_equal(gaps[..., 0], np.take(gaps[..., 0], np.arange(16) ^ 4, axis=2)),
        "paired spread",
    )
    return x, y, gaps, meta


def diagnostics(x, y, gaps):
    out = {}
    for g in range(2):
        group = {}
        for j, site in enumerate(p.SITES):
            a = gaps[:, g, :, j]
            mask = a[..., 0] == 0
            effects = {}
            for layout in t.LAYOUTS:
                delta = np.abs(
                    x[t.lookup("same", site, layout)][:, g]
                    - x[t.lookup("cross", site, layout)][:, g]
                )
                choices = [t.WIN(x[t.lookup(d, site, layout)][:, g]) for d in p.MASKS]
                any_change = delta.max(-1) > 0
                effects[layout] = {
                    "mismatch": int(any_change.sum()),
                    "identical_input_mismatch": int((mask & any_change).sum()),
                    "winner_changed": int((choices[0] != choices[1]).sum()),
                    "max": float(delta.max()),
                }
            group[site] = {
                "count": mask.size,
                "changed": int((~mask).sum()),
                "max": float(a[..., 0].max()),
                "relative_max": float(a[..., 1].max()),
                "effects": effects,
            }
        out[str(g)] = group
    return out


def wins(x, y, d, layout, cut):
    base = t.WIN(x["base"])
    good = base == y[0]
    w = {k: t.WIN(x[t.lookup(d, k, layout)]) for k in (*p.SITES, "other")}
    subset = good & (w["tag"] == y[1]) & (w["digits"] == y[1])
    keep = good & (w["both"] == y[0])
    whole = base[..., np.arange(16) ^ p.MASKS[d]] == y[0]
    rate = keep.sum(0) / np.maximum(1, good.sum(0))
    actual = {
        "tracked": good,
        "kept": keep,
        "double": subset,
        "recovered": subset & keep,
        "recovered_full": subset & keep & whole,
        "whole": whole,
        "both_rival": w["both"] == y[1],
        "tag_flip": w["tag"] == y[1],
        "digits_flip": w["digits"] == y[1],
        "unrelated_kept": good & (w["other"] == y[0]),
    }
    counts = {k: int(v.sum()) for k, v in actual.items()}
    forecast = p.predictions([])["pattern"]
    by_site = {
        site: {
            model: int((w[site] == y[int(exp == "rival")]).sum())
            for model, exp in forecast[f"{cut}.{site}"].items()
        }
        for site in w
    }
    return {
        "counts": counts,
        "predictions": by_site,
        "min_retention": float(rate.min()),
        "strong_retention": bool(rate.min() >= 0.9),
        "cells": {k: v.sum(0).tolist() for k, v in actual.items()},
    }
