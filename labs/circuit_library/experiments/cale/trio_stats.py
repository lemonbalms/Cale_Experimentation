"""Exact tails for discrete contrasts, two streamed runs for continuous margins."""

from collections import Counter

import numpy as np

from experiments.cale import trio_plan as p
from experiments.cale.causal_stats import check

DENOM = 40 * p.FAMILY


def exact_lower(values, *, denom=DENOM):
    """Convolve each stratum's empirical integer support 24 times."""
    check(
        len(values) == 96 and np.array_equal(values, np.rint(values)), "discrete units"
    )
    dist = {0: 1}
    for panel in np.asarray(values).reshape(4, 24):
        frequencies = Counter(map(int, panel))
        for _ in range(24):
            out = Counter()
            for x, w in dist.items():
                for y, n in frequencies.items():
                    out[x + y] += w * n
            dist = out
    total = 24**96
    check(sum(dist.values()) == total, "bootstrap mass")
    mass = 0
    for k in sorted(dist):
        mass += dist[k]
        if mass * denom >= total:
            return k / 96
    raise ValueError("missing lower tail")


def continuous_lower(a, seed, n=p.DRAWS, *, denom=DENOM):
    check(a.shape[0] == 96 and n >= denom, "continuous draws")
    rng = np.random.default_rng(seed)
    # Order statistic ceil(q*n), with no interpolation. Keep only the bottom tail.
    count = (n + denom - 1) // denom
    tail = np.full((count, a.shape[1]), np.inf)
    for start in range(0, n, 8192):
        size = min(8192, n - start)
        draws = rng.integers(0, 24, size=(size, 4, 24), dtype=np.int32)
        draws += 24 * np.arange(4 * size, dtype=np.int32).reshape(size, 4, 1)
        weights = np.bincount(draws.ravel(), minlength=96 * size).reshape(size, 96)
        z = np.concatenate((tail, weights.astype(float) @ a))
        tail = np.partition(z, count - 1, axis=0)[:count].copy()
    return tail.max(axis=0) / 96


def evaluate(terms, *, family=p.FAMILY):
    check(
        type(family) is int and family >= p.FAMILY and 0 < len(terms) <= family // 2,
        "testing budget",
    )
    denom = 40 * family
    margins = [k for k in terms if k.endswith(".margin")]
    x = np.column_stack([terms[k][0] for k in margins])
    check(x.shape == (96, len(margins)) and np.isfinite(x).all(), "continuous shape")
    lo = np.array([continuous_lower(x, seed, denom=denom) for seed in p.RANDOM]).T
    bounds = dict(zip(margins, lo.tolist(), strict=True))
    results = {}
    for k, (a, threshold) in terms.items():
        check(a.shape == (96,) and np.isfinite(a).all(), "paired rows")
        panels = a.reshape(4, 24).mean(1)
        lower = bounds[k] if k in bounds else [exact_lower(a, denom=denom)]
        results[k] = {
            "mean": round(float(a.mean()), 9),
            "threshold": threshold,
            "panels": panels.round(9).tolist(),
            "lower": [round(v, 9) for v in lower],
            "pass": bool(min(*lower, *panels) > threshold + 1e-12),
        }
    return results
