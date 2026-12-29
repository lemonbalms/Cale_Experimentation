"""Grade both the original behavior and the literal answer, retaining every input."""

import json

import numpy as np

from experiments.cale import flank_inputs as f
from experiments.cale import flank_screen as screen
from experiments.cale import lab_plan, preflight
from experiments.cale import lookup_report as r
from experiments.cale.causal_stats import check


def labels(rows):
    v = f.targets(rows)
    if "prompt_gold" in rows[0]:
        v["gold"] = [r["prompt_gold"] for r in rows]
    return tuple(np.array(v[k]).reshape(-1, 2, 16) for k in ("target", "rival", "gold"))


def reference(folder, spec, rows):
    seed = spec.verify(folder)
    check(len(rows) == 1536, "row count")
    a = np.full((1536, 4), np.nan)
    hashes = []
    for job in range(3):
        raw = preflight.read(folder / f"plain-{job}.json")
        ids = [i for i, v in enumerate(rows) if v["block"] % 3 == job]
        names = [rows[i]["id"] for i in ids]
        check(
            len(names) == 512
            and set(raw["scores"]) == set(names)
            and raw["seed"] == seed
            and lab_plan.digest(rows) == raw["rows"]
            and raw["rules"] == spec.SIGNED[seed]
            and lab_plan.digest(raw["input"]) == spec.INPUTS[seed],
            "baseline metadata",
        )
        a[ids] = [raw["scores"][k] for k in names]
        hashes.append(lab_plan.digest(raw))
    check(np.isfinite(a).all(), "nonfinite scores")
    return a, hashes


def grade(raw, y):
    features = r.b.features(raw, y)
    t = features["tracked"]
    n = len(t)
    check(t.shape == (n, 2, 16) and n in (48, 96), "design")
    pairs = {k: (t & t[..., np.arange(16) ^ b]).sum(0) for k, b in f.PAIRS.items()}
    level = int(t.sum(0).min())
    paired = min(int(q.min()) for q in pairs.values())
    panel = {
        k: float(features[k].reshape(-1, 24, 2, 16).mean(1).min())
        for k in ("score", "choice")
    }
    bounds = {k: r.bound(features[k]) for k in panel} if n == 96 else {}
    margin = min(level - 3 * n // 4, paired - 2 * n // 3)
    return {
        "pass": bool(
            margin >= 0
            and min(panel.values()) > 0
            and all(v["pass"] for v in bounds.values())
        ),
        "n": n,
        "margin": margin,
        "min_cell": level,
        "min_pair": paired,
        "pairs": {k: v.tolist() for k, v in pairs.items()},
        "tracked": int(t.sum()),
        "cells": t.sum(0).tolist(),
        "correct": [int(features["truth"][..., q : q + 8].sum()) for q in (0, 8)],
        "ties": int(features["ties"].sum()),
        "panel": panel,
        "bounds": bounds,
    }


def choose():
    results = {}
    for form in f.FORMS:
        spec = screen.Screening(form)
        rows = f.generate(f.DISCOVERY, form)
        raw, hashes = reference(f.ROOT / spec.name, spec, rows)
        results[form] = grade(raw.reshape(48, 2, 16, 4), labels(rows)) | {
            "references": hashes
        }
    passed = [key for key, v in results.items() if v["pass"]]
    return {
        "grades": results,
        "selected": max(
            passed,
            key=lambda k: (results[k]["margin"], results[k]["tracked"]),
            default=None,
        ),
    }


def confirm(group, spec):
    raw = []
    rows = []
    refs = []
    for seed in spec.COHORTS[group]:
        half = spec.generate(seed)
        a, d = reference(spec.ROOT / spec.SEEDS[seed], spec, half)
        raw.append(a)
        rows.extend(half)
        refs.extend(d)
    return grade(np.concatenate(raw).reshape(*r.DIMS, 4), labels(rows)) | {
        "references": refs
    }


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["screen"]:
        result = choose()
    else:
        from experiments.cale import flank_plan as p

        check(
            choose() == preflight.read(f.ROOT / "flank-selection.json"),
            "changed screen",
        )
        p.check_selection()
        result = {g: confirm(g, p) for g in f.COHORTS}
    print(json.dumps(result, allow_nan=False, indent=2))
