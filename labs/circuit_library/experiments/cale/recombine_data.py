"""Validate the unmodified model first, then reconstruct the six paired conditions."""

import json
from functools import lru_cache

import numpy as np

from experiments.cale import flank_baseline as reference
from experiments.cale import lab_plan, match_data, preflight
from experiments.cale import match_report as report
from experiments.cale import recombine_plan as p
from experiments.cale.causal_stats import check
from experiments.cale.tandem_report import WIN

SHAPE = (96, 4, 8)


def strength(z, y):
    check(z.shape == (*y.shape, 4) and np.isfinite(z).all(), "invalid scores")
    target = np.take_along_axis(z, y[..., None], axis=-1)[..., 0]
    rival = np.where(y[..., None] == np.arange(4), -np.inf, z).max(-1)
    return {
        "margin": target - rival,
        "choice": np.where(WIN(z) == y, 1.0, -1.0),
        "win": WIN(z),
    }


def grade(z, y):
    check(y.shape == SHAPE, "native shape")
    scores = strength(z, y)
    correct = scores["win"] == y
    paired = {
        str(k): (correct & correct[..., np.arange(8) ^ k]).sum(0).tolist()
        for k in range(1, 8)
    }
    tests = {}
    for metric in ("choice", "margin"):
        values = scores[metric].reshape(96, 32)
        panel = values.reshape(4, 24, 32).mean(1)
        bounds = report.lower(values)
        tests[metric] = {
            "mean": values.mean(0).tolist(),
            "panels": panel.tolist(),
            "lower": bounds.tolist(),
            "pass": bool(min(panel.min(), bounds.min()) > 1e-12),
        }
    cell = int(correct.sum(0).min())
    pair = int(np.min(list(paired.values())))
    return {
        "pass": cell >= 72 and pair >= 64 and all(v["pass"] for v in tests.values()),
        "correct": int(correct.sum()),
        "ties": int((scores["win"] == 4).sum()),
        "min_cell": cell,
        "min_pair": pair,
        "cells": correct.sum(0).tolist(),
        "paired": paired,
        "tests": tests,
    }


@lru_cache(maxsize=4)
def source(seed):
    rows = p.generate(seed)
    scores, refs = reference.reference(p.ROOT / p.SEEDS[seed], p, rows)
    return rows, scores, refs, p.predictions(rows)


def original(group):
    items = [source(seed) for seed in p.COHORTS[group]]
    scores = np.concatenate([item[1] for item in items]).reshape(*SHAPE, 4)
    refs = [r for item in items for r in item[2]]
    labels = {
        k: np.array([item[3][k] for item in items]).reshape(SHAPE)
        for k in ("original", "swapped", "reversed", "cross")
    }
    check(
        np.all(
            np.sort(np.stack(list(labels.values())), axis=0)
            == np.arange(4)[:, None, None, None]
        ),
        "four labels",
    )
    return scores, refs, labels


def native():
    check(p.unique() == 8784, "overlap")
    result = {}
    for group in p.COHORTS:
        scores, refs, labels = original(group)
        result[group] = grade(scores, labels["original"]) | {"references": refs}
    return result


def half(seed, mode):
    check(mode in p.MODES, "unknown edit")
    rows, base, hashes, pred = source(seed)
    folder = p.ROOT / p.SEEDS[seed]
    out = np.full((len(p.KEYS), len(rows), 4), np.nan)
    refs = []
    for j in range(3):
        obj = preflight.read(folder / f"trial-{mode}-{j}.json")
        ids = [i for i, r in enumerate(rows) if r["block"] % 3 == j]
        check(
            obj["seed"] == seed
            and obj["job"] == j
            and obj["mode"] == mode
            and obj["reference"] == hashes[j]
            and obj["ids"] == [rows[i]["id"] for i in ids]
            and obj["keys"] == p.KEYS
            and obj["rules"] == p.SIGNED[seed],
            "trial identity",
        )
        values = np.asarray(obj["scores"])
        check(
            values.shape == (len(p.KEYS), 512, 4)
            and np.array_equal(values[0], base[ids]),
            "native drift",
        )
        out[:, ids] = values
        times = [0, *obj["layers"], obj["seconds"]]
        check(
            len(times) == 6 and np.isfinite(times).all() and min(np.diff(times)) >= 0,
            "times",
        )
        refs.append(
            {
                "trial": lab_plan.digest(obj),
                "reference": hashes[j],
                "seconds": times[-1],
                "trace": match_data.audit_trace(obj["logs"], 2),
            }
        )
    check(np.isfinite(out).all(), "score coverage")
    x = dict(zip(p.KEYS, out.reshape(len(p.KEYS), 48, 4, 8, 4), strict=True))
    match_data.validate(x, None)
    donor, side = mode.split("-")
    swap = 0 if donor == "cue" else 1 << p.SIDES.index(side)
    y = np.asarray(pred["original"]).reshape(48, 4, 8)
    check(
        np.array_equal(y[..., np.arange(8) ^ swap].ravel(), pred["winner"][mode]),
        "unaligned prediction",
    )
    return x, refs


def gather(group, mode, native_refs):
    items = [half(s, mode) for s in p.COHORTS[group]]
    refs = [v for _, logs in items for v in logs]
    check([v["reference"] for v in refs] == native_refs, "reference changed")
    return {k: np.concatenate([half_x[k] for half_x, _ in items]) for k in p.KEYS}, refs


if __name__ == "__main__":
    print(json.dumps(native(), allow_nan=False, indent=2))
