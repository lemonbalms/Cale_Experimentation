"""Derive one static row permutation per input table and check it over all addresses."""

import numpy as np

from experiments.cale import lab_plan
from experiments.cale import lexical_plan as plan
from experiments.cale.causal_stats import check


def derive(addresses, bit):
    x = np.asarray(addresses)
    check(x.shape[0] == 8 and bit in (1, 2) and x.dtype.kind in "iu", "calibration")
    y = x[np.arange(8) ^ bit]
    diff = x != y
    pairs = dict(zip(x[diff].tolist(), y[diff].tolist(), strict=True))
    check(
        pairs and all(a != b and pairs.get(b) == a for a, b in pairs.items()),
        "not an involution",
    )
    verify(x, bit, pairs)
    return dict(sorted(pairs.items()))


def verify(addresses, bit, pairs):
    """A changed row must never be read in an unchanged slot, including other tokens."""
    x = np.asarray(addresses)
    check(x.shape[0] % 8 == 0 and bit in (1, 2) and x.dtype.kind in "iu", "batch")
    peer = x[np.arange(len(x)) ^ bit]
    hit = np.isin(x, list(pairs), kind="sort")
    check(np.array_equal(hit, x != peer), "address collision or missing row")
    a = x[hit]
    b = peer[hit]
    keys = np.array(sorted(pairs))
    check(
        len(keys)
        and np.array_equal(np.unique(a), keys)
        and np.array_equal(
            np.array([pairs[k] for k in keys])[np.searchsorted(keys, a)], b
        ),
        "inconsistent row match",
    )
    return hit


def coverage(tokens, grams, maps):
    n = len(tokens)
    check(tokens.shape == (n, 94) and grams.shape == (n, 94, 16), "lookup shape")
    check(set(maps) == set(plan.source.SIDES), "missing side")
    for table in plan.TABLES:
        check(set(maps["left"][table]).isdisjoint(maps["right"][table]), "overlap")
    out = {}
    for i, side in enumerate(plan.source.SIDES):
        bit = 1 << i
        a = verify(tokens, bit, maps[side]["token"])
        b = verify(grams, bit, maps[side]["ngram"])
        want = np.zeros_like(a)
        want[:, plan.source.positions(side)["target"]] = True
        check(np.array_equal(a, want), "unrelated token")
        two = want | np.roll(want, 1, axis=1)
        three = two | np.roll(want, 2, axis=1)
        check(
            (b[:, :, :8] == two[:, :, None]).all()
            and (b[:, :, 8:] == three[:, :, None]).all(),
            "unexpected ngram support",
        )
        out[side] = {"token": int(a.sum()), "ngram": int(b.sum())}
    return out


def signature(pairs):
    return lab_plan.digest([[int(k), int(pairs[k])] for k in sorted(pairs)])


def direction(delta, table, address, index):
    check(index in (0, 1) and table in plan.TABLES, "unregistered control")
    gen = np.random.Generator(
        np.random.PCG64([plan.SEEDS[index], plan.TABLES.index(table), int(address)])
    )
    return gen.permutation(delta) * gen.choice([-1, 1], size=delta.shape)
