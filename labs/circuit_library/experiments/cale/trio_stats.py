"""Exact tails for discrete contrasts, two streamed runs for continuous margins."""

from collections import Counter

import numpy as np

from experiments.cale import trio_plan as p
from experiments.cale.causal_stats import check

DENOM = 40 * p.FAMILY


def exact_lower(values, *, denom=DENOM, strata=4):
    """Convolve each stratum's empirical integer support 24 times."""
    check(
        strata in (1, 3, 4)
        and len(values) == 24 * strata
        and np.array_equal(values, np.rint(values)),
        "discrete units",
    )
    dist = {0: 1}
    for panel in np.asarray(values).reshape(strata, 24):
        frequencies = Counter(map(int, panel))
        for _ in range(24):
            out = Counter()
            for x, w in dist.items():
                for y, n in frequencies.items():
                    out[x + y] += w * n
            dist = out
    total = 24 ** len(values)
    check(sum(dist.values()) == total, "bootstrap mass")
    mass = 0
    for k in sorted(dist):
        mass += dist[k]
        if mass * denom >= total:
            return k / len(values)
    raise ValueError("missing lower tail")


def continuous_lower(a, seed, n=p.DRAWS, *, denom=DENOM, strata=4):
    units = 24 * strata
    check(
        strata in (1, 3, 4) and a.shape[0] == units and n >= denom, "continuous draws"
    )
    rng = np.random.default_rng(seed)
    # Order statistic ceil(q*n), with no interpolation. Keep only the bottom tail.
    count = (n + denom - 1) // denom
    tail = np.full((count, a.shape[1]), np.inf)
    for start in range(0, n, 8192):
        size = min(8192, n - start)
        draws = rng.integers(0, 24, size=(size, strata, 24), dtype=np.int32)
        draws += 24 * np.arange(strata * size, dtype=np.int32).reshape(size, strata, 1)
        weights = np.bincount(draws.ravel(), minlength=units * size).reshape(
            size, units
        )
        z = np.concatenate((tail, weights.astype(float) @ a))
        tail = np.partition(z, count - 1, axis=0)[:count].copy()
    return tail.max(axis=0) / units


def evaluate(terms, *, family=p.FAMILY, strata=4):
    check(type(strata) is int and strata in (1, 3, 4), "strata")
    units = 24 * strata
    check(
        type(family) is int and family >= p.FAMILY and 0 < len(terms) <= family // 2,
        "testing budget",
    )
    denom = 40 * family
    margins = [k for k in terms if k.endswith(".margin")]
    x = np.column_stack([terms[k][0] for k in margins])
    check(x.shape == (units, len(margins)) and np.isfinite(x).all(), "continuous shape")
    lo = np.array(
        [continuous_lower(x, seed, denom=denom, strata=strata) for seed in p.RANDOM]
    ).T
    bounds = dict(zip(margins, lo.tolist(), strict=True))
    results = {}
    for k, (a, threshold) in terms.items():
        check(a.shape == (units,) and np.isfinite(a).all(), "paired rows")
        panels = a.reshape(strata, 24).mean(1)
        lower = (
            bounds[k] if k in bounds else [exact_lower(a, denom=denom, strata=strata)]
        )
        results[k] = {
            "mean": round(float(a.mean()), 9),
            "threshold": threshold,
            "panels": panels.round(9).tolist(),
            "lower": [round(v, 9) for v in lower],
            "pass": bool(min(*lower, *panels) > threshold + 1e-12),
        }
    return results
