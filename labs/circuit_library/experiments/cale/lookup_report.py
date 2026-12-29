"""Rebuild the native gate, full contrasts and row predictions from sealed scores."""

import json
import sys
from functools import lru_cache

import numpy as np

from experiments.cale import binding_screen as b
from experiments.cale import lab_plan, preflight
from experiments.cale import lookup_plan as p
from experiments.cale.causal_stats import check

DIMS = (96, 2, 16)
NATIVE = "label.plain.anchor"
CUTOFF = 0.025 / 512


@lru_cache(maxsize=2)
def weights(size=24):
    check(size in (12, 24), "stratum size")
    gen = np.random.default_rng(291953)
    strata = []
    for _ in range(4):
        draws = gen.integers(0, size, (100000, size))
        bins = np.bincount(
            (draws + size * np.arange(100000)[:, None]).ravel(), minlength=100000 * size
        )
        strata.append(bins.reshape(-1, size))
    return np.hstack(strata) / (4 * size)


def bound(x):
    check(x.shape == DIMS and np.isfinite(x).all(), "contrast")
    flat = x.reshape(96, -1)
    panel = flat.reshape(4, 24, 32).mean(1).min(0)
    avg = flat.mean(0)
    # Omit constant columns. The resampled means there equal the input.
    low = flat[0].copy().astype(float)
    varying = (flat != flat[:1]).any(0)
    if varying.any():
        sample = weights() @ flat[:, varying]
        low[varying] = np.quantile(sample, CUTOFF, axis=0)
    bad = (low <= 1e-12) | (panel <= 0)
    worst = int(low.argmin())
    return {
        "pass": not bool(bad.any()),
        "passing": int((~bad).sum()),
        "mean": round(float(avg.mean()), 8),
        "lower": round(float(low.min()), 8),
        "panel": round(float(panel.min()), 8),
        "worst": list(divmod(worst, 16)),
        "failed": [list(divmod(int(i), 16)) for i in np.flatnonzero(bad)],
    }


def native(f):
    tracked = f["tracked"]
    total = tracked.sum(0)
    pairs = {
        k: v
        for k, v in b.pairs(tracked, "all").items()
        if k in ("label", "slot", "particle", "standard")
    }
    check(len(pairs) == 4, "paired controls")
    bounds = {k: bound(f[k]) for k in ("score", "choice")}
    passed = (
        total.min() >= 72
        and min(v.min() for v in pairs.values()) >= 64
        and all(t["pass"] for t in bounds.values())
    )
    return {
        "pass": bool(passed),
        "tracked": int(total.sum()),
        "min_tracked": int(total.min()),
        "cells": total.tolist(),
        "min_pairs": {k: int(v.min()) for k, v in pairs.items()},
        "pairs": {k: v.tolist() for k, v in pairs.items()},
        "correct": [int(f["truth"][..., i::2].sum()) for i in range(2)],
        "ties": int(f["ties"].sum()),
        "gap": float(f["gap"].mean()),
        "bounds": bounds,
    }


def load(seed, plain=False):
    folder = p.ROOT / p.SEEDS[seed]
    check(p.verify(folder) == seed, "plan")
    rows = p.m.p.generate(seed)
    raw = {}
    signatures = []
    values = {}
    errors = []
    sizes = {}
    for j in range(3):
        ref = preflight.read(folder / f"plain-{j}.json")
        ids = [r["id"] for r in rows if r["block"] % 3 == j]
        digest = lab_plan.digest(ref)
        check(
            ref["seed"] == seed
            and ref["rows"] == lab_plan.digest(rows)
            and ref["rules"] == p.SIGNED[seed]
            and lab_plan.digest(ref["input"]) == p.INPUTS[seed]
            and set(ref["scores"]) == set(ids),
            "input",
        )
        signatures.append(digest)
        raw.update(ref["scores"])
        if plain:
            continue
        data = preflight.read(folder / f"reads-{j}.json")
        check(
            data["reference"] == digest
            and data["rules"] == p.SIGNED[seed]
            and set(data["scores"]) == p.arms(),
            "readouts",
        )
        signatures.append(lab_plan.digest(data))
        logs = data["logs"]
        check(
            len(logs) == 64 and [item for row in logs for item in row["ids"]] == ids,
            "order",
        )
        for entry in logs:
            errors.append(entry["max_error"])
            check(
                set(entry["size"])
                == {k.removesuffix(".null0") for k in p.arms() if k.endswith(".null0")},
                "norm keys",
            )
            for key, v in entry["size"].items():
                check(len(v) == 8 and all(np.isfinite(v)) and min(v) >= 0, "norm")
                sizes.setdefault(key, []).extend(v)
        for key, scores in data["scores"].items():
            check(np.shape(scores) == (512, 4), "readout")
            values.setdefault(key, {}).update(zip(ids, scores, strict=True))

    def matrix(v):
        x = np.array([v[r["id"]] for r in rows], dtype=float)
        check(x.shape == (1536, 4) and np.isfinite(x).all(), "row coverage")
        return x.reshape(48, 2, 16, 4)

    if plain:
        values = {NATIVE: raw}
    check(
        all(values[k] == raw for k in values if k.endswith(".plain.anchor"))
        and (plain or 0 <= max(errors) <= 1e-9),
        "native replay",
    )
    return (
        rows,
        {k: matrix(v) for k, v in values.items()},
        {
            "hashes": signatures,
            "max_error": max(errors, default=0),
            "mean_size": {k: float(np.mean(v)) for k, v in sizes.items()},
        },
    )


def gather(pair, plain):
    batches = [load(s, plain) for s in pair]
    inputs = [r for rows, _, _ in batches for r in rows]
    scores = {k: np.concatenate([v[k] for _, v, _ in batches]) for k in batches[0][1]}
    y = tuple(
        np.concatenate(x)
        for x in zip(*(b.keys(rows) for rows, _, _ in batches), strict=True)
    )
    return inputs, scores, y, [r for _, _, r in batches]


def counts(v, origin, y, base, expected):
    win = b.common.winner(v)
    target, rival, truth = y
    ok = origin == target
    first = (ok & (win == target)).sum(0)
    n = ok.sum(0)
    at = b.common.winner(base)
    to_rival = ok & (win == rival)
    return {
        "opposite": int(to_rival.sum()),
        "keep": int(first.sum()),
        "min_keep": float((first / np.maximum(n, 1)).min()),
        "changed": int(((win != at) & (win < 4) & (at < 4)).sum()),
        "ties": int((win == 4).sum()),
        "new": int((to_rival & (at == target)).sum()),
        "back": int((ok & (at == rival) & (win == target)).sum()),
        "correct": int((win == truth).sum()),
        "predicted": int((expected == win).sum()),
        "correctness_predicted": int(((expected == truth) == (win == truth)).sum()),
        "transition_predicted": int(
            (
                ((expected != target) & (win == rival))
                | ((expected == target) & (win == target))
            )[ok].sum()
        ),
    }


def estimate(data, background, metric):
    groups = {}
    tests = {}
    for d in p.MASKS:
        prefix = f"{d}.{background}."
        x = {
            k.removeprefix(prefix): v[metric]
            for k, v in data.items()
            if k.startswith(prefix)
        }
        x.update(cut_key=x["value"], cut_value=x["key"])
        groups[d] = {}
        for k in (*p.TERMS, "cut_key", "cut_value"):
            reverse = k.startswith("cut_")
            start = x["all" if reverse else "anchor"]
            contrast = (x[k] - start) if reverse else (start - x[k])
            groups[d][k] = contrast
            if d == "label":
                tests[k] = {"raw": bound(contrast)}
                for i in range(2):
                    tests[k][f"null{i}"] = bound(
                        contrast - np.abs(start - x[f"{k}.null{i}"])
                    )
    label = groups["label"]
    for k, v in label.items():
        tests[k]["slot"] = bound(v - groups["slot"][k])
    passed = {k: all(term["pass"] for term in v.values()) for k, v in tests.items()}
    parents = {"all": passed["all"]}
    preferences = {}
    for siblings in (("key", "value"), p.PARTS):
        for k in siblings:
            parents[k] = parents["all"] and passed[k] and passed["cut_" + k]
        for k in siblings:
            # All pairwise raw contrasts are descriptive except preregistered V and digits.
            if k not in ("value", "digits"):
                continue
            pair = {
                prefix + other: bound(label[prefix + k] - label[prefix + other])
                for other in siblings
                if other != k
                for prefix in ("", "cut_")
            }
            preferences[k] = {
                "pass": parents[k] and all(t["pass"] for t in pair.values()),
                "tests": pair,
            }
    return {"effects": tests, "passes_with_parent": parents, "preferences": preferences}


def one(pair, plain=False):
    rows, scores, y, refs = gather(pair, plain)
    features = {k: b.features(v, y) for k, v in scores.items()}
    screen = native(features[NATIVE])
    if plain:
        return screen
    pred = p.forecasts(rows)
    origin = b.common.winner(scores[NATIVE])
    check(
        np.array_equal(y[0].ravel(), pred["target"])
        and np.array_equal(y[1].ravel(), pred["rival"]),
        "prediction mapping",
    )
    table = {}
    for k in p.names():
        anchor = k.rsplit(".", 1)[0] + ".anchor"
        expected = y[int(pred["outcomes"][k] == "rival")]
        table[k] = counts(scores[k], origin, y, scores[anchor], expected)
    tests = {
        bg: {metric: estimate(features, bg, metric) for metric in ("score", "choice")}
        for bg in p.BACKGROUNDS
    }
    return {"native": screen, "counts": table, "tests": tests, "refs": refs}


def report():
    records = {k: one(pair) for k, pair in p.COHORTS.items()}
    eligible = all(x["native"]["pass"] for x in records.values())
    joint = {}
    for bg in p.BACKGROUNDS:

        def across(metric, bg=bg):
            return [x["tests"][bg][metric] for x in records.values()]

        joint[bg] = {}
        for metric in ("score", "choice"):
            both = across(metric)
            joint[bg][metric] = {
                k: eligible and all(d["passes_with_parent"][k] for d in both)
                for k in both[0]["passes_with_parent"]
            }
            for k in ("value", "digits"):
                joint[bg][metric][k + "_preference"] = eligible and all(
                    d["preferences"][k]["pass"] for d in both
                )
        joint[bg]["retention"] = all(
            x["counts"][f"slot.{bg}.{k}"]["min_keep"] >= 0.9
            for x in records.values()
            for k in ("anchor", *p.TERMS)
        )
    return {
        "distinct": p.history(),
        "all_native": eligible,
        "joint": joint,
        "cohorts": records,
    }


if __name__ == "__main__":
    if sys.argv[1:] == ["plain"]:
        print(json.dumps({k: one(v, True) for k, v in p.COHORTS.items()}, indent=2))
    else:
        print(json.dumps(report(), indent=2, allow_nan=False))
