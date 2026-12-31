"""Bind twelve independent shards to the source, physical filters and score identities."""

import numpy as np

from experiments.cale import pivot_arrival as p
from experiments.cale import pivot_writebridge_verify as bridge
from experiments.cale.causal_stats import check


def audit(y):
    check(y.shape == (2, len(p.ARMS), 192, 2, 2, 2, 2, 9), "job interleave")
    z = dict(zip(p.ARMS, y.swapaxes(0, 1), strict=True))
    for arm in p.BASE:
        for key, target in (("w0", "m3"), ("w15", "m11")):
            check(
                np.array_equal(z[key + "." + arm], z[target + "." + arm]),
                "independent write replay",
            )


def batch(root, c):
    y, doc = bridge.collect(root, p, tag="arrival", num=821, rotations=4, cohort=c)
    audit(y)
    check(doc["suffixComparisons"] == 1536, "four layers and two complete directions")
    return y, doc


def collect(root):
    cohorts, docs = zip(*(batch(root, c) for c in range(p.COHORTS)), strict=True)
    check(len({h for d in docs for h in d["sources"]}) == 12, "independent files")
    return np.concatenate(cohorts, axis=2), list(docs)
