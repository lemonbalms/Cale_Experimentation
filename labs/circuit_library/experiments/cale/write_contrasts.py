"""Paired tests for the locked factorial experiment, with separate precision checks."""

from functools import lru_cache

import numpy as np

from experiments.cale import axis_results as a
from experiments.cale import causal_writeparts as p
from experiments.cale.causal_stats import check

LABELS = ("effect", "ctrl1", "ctrl2", "rot1", "rot2", "rot1_g", "rot2_g")


@lru_cache(maxsize=1)
def weights():
    rng = np.random.default_rng(p.RNG)
    n = p.DRAWS
    parts = []
    for _ in range(2):
        ix = rng.integers(24, size=(n, 24)) + 24 * np.arange(n)[:, None]
        parts.append(np.bincount(ix.ravel(), minlength=n * 24).reshape(n, 24))
    return np.hstack(parts).astype(float)


def intervals(vectors, *, multiplicity=None):
    w = weights()
    tail = 0.025 / (p.MULTIPLICITY if multiplicity is None else multiplicity)
    check(
        vectors.ndim == 2 and vectors.shape[0] == 48 and np.isfinite(vectors).all(),
        "paired inputs",
    )
    bounds = []
    for start in range(0, vectors.shape[1], 24):
        data = vectors[:, start : start + 24]
        samples = w @ data / 48
        bounds.append(np.quantile(samples, [tail, 1 - tail], axis=0))
    lo, hi = np.hstack(bounds)
    values = np.stack(
        [lo, vectors.mean(0), hi, vectors[:24].mean(0), vectors[24:].mean(0)], axis=1
    )
    # Quantiles of discrete choices may carry a platform-dependent signed zero.
    values = values.round(10)
    values[values == 0] = 0.0
    return [
        {"ci": u[:3], "panels": u[3:], "passes": min(u[0], *u[3:]) > 0}
        for u in values.tolist()
    ]


def contrasts(data, e, reference=None):
    v = {k: t[:, 0] for k, t in a.paired(data, e).items()}
    r = (
        v
        if reference is None
        else {k: t[:, 0] for k, t in a.paired(reference, e).items()}
    )
    edges = {}
    for label, (x, y) in p.EDGES.items():
        obs = [v[p.cell(x, k)] - v[p.cell(y, k)] for k in p.SETS]
        rotated = [r[p.cell(x)] - r[rot + "_" + label] for rot in p.ROT]
        edges[label] = np.stack(obs + rotated)
    edges["loss"] = np.stack([v["base"] - v[p.cell("11", k)] for k in p.SETS])
    return v["base"], edges


def tests(edges):
    out = {"loss": edges["loss"], "total": edges["total"]}
    for factor, other in (("f", "g"), ("g", "f")):
        for i in "01":
            k = factor + i
            out[k] = edges[k]
            out["minus_" + k] = -edges[k]
            for j in "01":
                out[factor + "_over_" + other + i + j] = edges[k] - abs(
                    edges[other + j]
                )
    f = edges["f1"] - edges["f0"]
    g = edges["g1"] - edges["g0"]
    check(np.allclose(f[:3], g[:3], rtol=0, atol=1e-10), "factor identity")
    diff = np.vstack([f, g[3:]])
    out["interaction"] = diff
    out["minus_interaction"] = -diff
    return out


def decision(base, rows):
    def yes(*keys):
        return all(rows[k]["passes"] for k in keys)

    loss = base["passes"] and yes("loss")
    full = loss and yes("total")
    result = {"loss": loss, "amplification": full}
    for key, other in (("f", "g"), ("g", "f")):
        for prefix in ("", "minus_"):
            k = prefix + key
            result[k] = full and yes(k + "0", k + "1")
        tag = key + "_over_" + other
        result[tag] = result[key] and yes(*(tag + i + j for i in "01" for j in "01"))
    for key in ("interaction", "minus_interaction"):
        result[key] = full and yes(key)
    check(len(result) * 3 == p.MULTIPLICITY, "family")
    return result


def evaluate(data, e, reference=None):
    native, edges = contrasts(data, e, reference)
    terms = tests(edges)
    values = [native]
    for m in terms.values():
        values.extend([m[0], *(m[0] - abs(x) for x in m[1:])])
    it = iter(intervals(np.stack(values, axis=1)))
    base = next(it)
    rows = {}
    for k, m in terms.items():
        tab = {name: next(it) for name in LABELS[: len(m)]}
        rows[k] = {"tests": tab, "passes": all(x["passes"] for x in tab.values())}
    check(next(it, None) is None, "contrast count")
    return {"base": base, "tests": rows, "passed": decision(base, rows)}


def confirm(cells):
    passes = {}
    for metric in ("signal", "score", "winner"):
        series = list(cells[metric].values())
        if metric == "signal":
            series.extend(cells["unrounded"].values())
        passes[metric] = {
            k: all(item["passed"][k] for item in series) for k in series[0]["passed"]
        }
    return passes
