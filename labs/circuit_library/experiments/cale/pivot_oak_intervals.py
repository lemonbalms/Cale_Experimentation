"""Descriptive paired intervals with each four-wording stem sampled as one unit."""

import numpy as np

from experiments.cale.causal_stats import check

SEED = 4532026
DRAWS = 10000


def bootstrap(block, counts):
    x = np.asarray(block, dtype=np.float64)
    check(x.shape == (96, 4) and np.isfinite(x).all(), "joint wording block")
    means = x.mean(1)
    values = (counts @ means) / 96
    lo, hi = np.quantile(values, [0.025, 0.975])
    return [float(means.mean()), float(lo), float(hi)]


def intervals(trials):
    # Exactly the same stem draws across panels, wordings and counterfactuals.
    rng = np.random.Generator(np.random.PCG64(SEED))
    counts = rng.multinomial(96, np.ones(96) / 96, size=DRAWS).astype(float)
    return {
        name: {k: bootstrap(np.stack(v, axis=1), counts) for k, v in cells.items()}
        for name, cells in trials.items()
    }
