"""Independent native checks, paired tests and score authentication for studies 212/213."""

import json
import sys
from pathlib import Path

import numpy as np

from experiments.cale import lab_plan, lookup_report, match_data, preflight
from experiments.cale import spacing_plan as p
from experiments.cale.causal_stats import check
from experiments.cale.recombine_data import strength

SHAPE = (96, 6, 2, 2, 2)
BUDGET = 2048


def tests(terms, *, size=24):
    names = list(terms)
    a = np.column_stack([terms[k] for k in names])
    check(
        size in (12, 24)
        and len(names) <= BUDGET
        and a.shape == (4 * size, len(names))
        and np.isfinite(a).all(),
        "paired list means",
    )
    panels = a.reshape(4, size, -1).mean(1)
    bounds = a[0].copy()
    varying = np.flatnonzero((a != a[0]).any(0))
    for i in range(0, len(varying), 32):
        ix = varying[i : i + 32]
        bounds[ix] = np.quantile(
            lookup_report.weights(size) @ a[:, ix], 0.025 / BUDGET, axis=0
        )
    means = a.mean(0)
    return {
        name: {
            "mean": round(float(means[i]), 9),
            "lower": round(float(bounds[i]), 9),
            "panels": panels[:, i].round(9).tolist(),
            "pass": bool(min(bounds[i], panels[:, i].min()) > 1e-12),
        }
        for i, name in enumerate(names)
    }


def labels(rows):
    return np.array([r["prompt_gold"] for r in rows]).reshape(SHAPE)


def grade(z, y, spellings=p.FORMS):
    shape = (96, len(spellings), 2, 2, 2)
    check(y.shape == shape and np.all((y >= 0) & (y < 4)), "native shape")
    obs = strength(z, y)
    correct = (obs["win"] == y).reshape(96, len(spellings), 8)
    paired = {
        str(k): (correct & correct[..., np.arange(8) ^ k]).sum(0).tolist()
        for k in range(1, 8)
    }
    contrasts = tests(
        {
            f"{metric}.{j}": v
            for metric in ("choice", "margin")
            for j, v in enumerate(obs[metric].reshape(96, -1).T)
        }
    )
    forms = {}
    for j, f in enumerate(spellings):
        baseline = correct[:, 1]
        right = correct[:, j]
        forms[str(f)] = {
            "n": right.size,
            "correct": int(right.sum()),
            "ties": int((obs["win"][:, j] == 4).sum()),
            "vs_default": {
                "lost": int((baseline & ~right).sum()),
                "recovered": int((~baseline & right).sum()),
                "changed_winner": int((obs["win"][:, j] != obs["win"][:, 1]).sum()),
            },
            "margin": float(obs["margin"][:, j].mean()),
        }
    cell = int(correct.sum(0).min())
    pair = int(np.min(list(paired.values())))
    return {
        "correct": int(correct.sum()),
        "min_cell": cell,
        "min_pair": pair,
        "forms": forms,
        "cells": correct.sum(0).tolist(),
        "paired": paired,
        "tests": contrasts,
        "pass": bool(
            cell >= 72 and pair >= 64 and all(v["pass"] for v in contrasts.values())
        ),
    }


def reference(root, seed, *, spec=p, size=768):
    folder = root / spec.SEEDS[seed]
    check(spec.verify(folder) == seed, "panel")
    rows = spec.generate(seed)
    scores = np.full((len(rows), 4), np.nan)
    refs = []
    for job in range(3):
        raw = preflight.read(folder / f"plain-{job}.json")
        indices = [i for i, r in enumerate(rows) if r["block"] % 3 == job]
        ids = [rows[i]["id"] for i in indices]
        check(
            len(ids) == size
            and raw["seed"] == seed
            and lab_plan.digest(rows) == raw["rows"]
            and raw["rules"] == spec.SIGNED[seed]
            and lab_plan.digest(raw["input"]) == spec.INPUTS[seed]
            and set(ids) == set(raw["scores"]),
            "baseline metadata",
        )
        a = np.array([raw["scores"][key] for key in ids])
        check(a.shape == (size, 4) and np.isfinite(a).all(), "native values")
        scores[indices] = a
        refs.append(lab_plan.digest(raw))
    check(np.isfinite(scores).all(), "native coverage")
    return rows, scores, refs


def cohort(root, group):
    first, second = [reference(root, s) for s in p.COHORTS[group]]
    rows = first[0] + second[0]
    z = np.concatenate([first[1], second[1]]).reshape(*SHAPE, 4)
    return grade(z, labels(rows)) | {"references": first[2] + second[2]}


def native(root=p.ROOT):
    check(p.unique() == 9168, "list overlap")
    return {g: cohort(root, g) for g in p.COHORTS}


def gate(root):
    original = preflight.read(root / "spacing-native.json")
    check(set(original) == set(p.COHORTS), "bad summary")
    for g in p.COHORTS:
        fresh = cohort(root, g)
        check(original[g] == fresh and fresh["pass"], "native gate")
    return original


def identity(rows, ref, job):
    return {
        "seed": ref["seed"],
        "job": job,
        "rules": ref["rules"],
        "reference": lab_plan.digest(ref),
        "keys": p.KEYS,
        "ids": [r["id"] for r in rows if r["block"] % 3 == job],
    }


def verify_scores(z, base):
    check(
        z.shape == (len(p.KEYS), len(base), 4)
        and len(base) > 0
        and len(base) % 8 == 0
        and np.isfinite(z).all(),
        "score shape",
    )
    by = dict(zip(p.KEYS, z, strict=True))
    check(
        np.array_equal(by["base"], base)
        and np.array_equal(by["full"], base[np.arange(len(base)) ^ 1]),
        "failed reference",
    )
    for cut in p.CUTS:
        for tail in ("", ".fixed"):
            check(
                np.array_equal(by[cut + ".rescue" + tail], by["lj" + tail])
                and np.array_equal(by[cut + ".revert" + tail], by["l" + tail]),
                "failed restoration",
            )


def audit(logs, expected_count=96):
    check(len(logs) == expected_count, "batch count")
    expected = {
        cut + "." + action for cut in p.CUTS for action in ("edit", "block", "keep")
    }
    check(all(set(entry) == expected for entry in logs), "missing control")
    out = {}
    for key in sorted(expected):
        records = [entry[key] for entry in logs]
        lengths = np.stack([match_data.rotations(r, 2) for r in records])
        check(np.isfinite([r["cos"] for r in records]).all(), "invalid rotation")
        out[key] = {
            "error": max(r["error"] for r in records),
            "min_length": float(lengths.min()),
            "zeros": int((lengths == 0).sum()),
        }
    return out


def half(root, seed):
    rows, base, refs = reference(root, seed)
    folder = root / p.SEEDS[seed]
    return assemble(folder, rows, base, refs, "spacing", identity, audit)


def assemble(folder, rows, base, refs, prefix, identify, inspect):
    z = np.full((len(p.KEYS), len(rows), 4), np.nan)
    sums = []
    for job in range(3):
        part = preflight.read(folder / f"{prefix}-{job}.json")
        native = preflight.read(folder / f"plain-{job}.json")
        keys = identify(rows, native, job)
        check(
            keys["reference"] == refs[job]
            and all(part[k] == v for k, v in keys.items()),
            "wrong trial",
        )
        indices = [i for i, r in enumerate(rows) if r["block"] % 3 == job]
        values = np.array(part["scores"])
        verify_scores(values, base[indices])
        z[:, indices] = values
        sums.append(
            {
                "reference": refs[job],
                "trial": lab_plan.digest(part),
                "controls": inspect(part["logs"]),
            }
        )
    verify_scores(z, base)
    return rows, z, sums


if __name__ == "__main__":
    print(
        json.dumps(
            native(Path(sys.argv[1]) if len(sys.argv) > 1 else p.ROOT),
            allow_nan=False,
            indent=2,
        )
    )
