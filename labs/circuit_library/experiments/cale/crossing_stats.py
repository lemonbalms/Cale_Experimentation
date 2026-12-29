"""Paired, precommitted comparisons. Each list has the same weight."""

import numpy as np

from experiments.cale import crossing_plan as p
from experiments.cale import trio_stats
from experiments.cale.causal_stats import check
from experiments.cale.recombine_data import strength

LABELS = np.array([[0, 1], [0, 1]])
DEST = np.array([[p.ABC.index(c) for c in w[:2]] for w in p.MAPS])
REFERENCES = ("clean", "sham1", "sham2")


def targets(batch):
    # Each map, list, slot, source, four logits.
    check(batch.shape == (3, 96, 2, 2, 4), "matched panel")
    y = np.broadcast_to(DEST[:, None, None, :], batch.shape[:-1])
    obs = strength(batch, y)
    return {
        "choice": (obs["choice"] > 0).astype(int),
        "margin": obs["margin"],
        "retained": (obs["win"] == LABELS).astype(int),
    }


def summarize(obs):
    return {
        key: values.mean(axis=1).round(8).tolist()
        if key == "margin"
        else values.sum(axis=1).tolist()
        for key, values in obs.items()
    }


def matched(rows, panels, *, physical=False):
    baseline = [p.matched(r) for r in panels]

    def scores(tag):
        return np.array(
            [
                [row[tag][i] for i in idx]
                for row, idx in zip(rows, baseline, strict=True)
            ]
        ).reshape(96, 2, 2, 4)

    z = {"clean": targets(np.stack([scores("clean")] * 3))}
    for kind in p.EDITS:
        for pos in ("all",) if physical else p.POSITIONS:
            z[f"{kind}.{pos}"] = targets(
                np.stack([scores(f"{w}.{kind}.{pos}") for w in p.MAPS])
            )
    return z


def comparisons(z, *, physical=False):
    # Discrete quantities use sums for exact convolution. Report divisors explicitly.
    tests = {}
    divisor = {}
    for metric in ("choice", "margin"):
        den = 2 if metric == "choice" else 1

        def record(name, a, denom=den, field=metric):
            key = name + "." + field
            check(key not in tests and a.shape == (96,), "test definition")
            tests[key] = (a, 0)
            divisor[key] = denom

        def at(kind, pos="all", field=metric):
            return z["clean" if kind == "clean" else kind + "." + pos][field]

        def gap(kind, pos, scale=den):
            # B - A, each sent to C and D exactly once.
            v = at(kind, pos)[1:]
            return (v[..., 1] - v[..., 0]).sum(0) * (scale / 2)

        for pos in ("all",) if physical else p.POSITIONS:
            d = gap("write", pos)
            record("source." + pos + ".zero", d[:, 0])
            for kind in REFERENCES:
                x = d - gap(kind, pos)
                record("source." + pos + "." + kind, x[:, 0])
                record("slot." + pos + "." + kind, x[:, 0] - x[:, 1])
        v = at("write")[:, :, 0, :]
        for j, m in enumerate(p.MAPS[1:], 1):
            record("shared.map." + m, v[j, :, 1] - v[j, :, 0], 1)
            k = 3 - j
            check(DEST[j, 0] == DEST[k, 1], "common destination")
            record("shared.target." + p.ABC[DEST[j, 0]], v[k, :, 1] - v[j, :, 0], 1)
        routes = (
            ("all", "keep55"),
            ("only55", "only62"),
            ("only55", "keep55"),
            ("all", "only55"),
        )
        for high, low in () if physical else routes:
            name = "route." + high + "-" + low + "."
            delta = gap("write", high) - gap("write", low)
            record(name + "zero", delta[:, 0])
            for kind in p.EDITS[1:]:
                record(name + kind, (delta - gap(kind, high) + gap(kind, low))[:, 0])
        for j, m in enumerate(p.MAPS):
            for kind in REFERENCES:
                record(
                    "map." + m + "." + kind,
                    (v[j] - at(kind)[j, :, 0, :]).sum(1) * (den / 2),
                )
    check(
        len(tests) == (40 if physical else 106)
        and 2 * (106 + 16) <= p.old.trio_plan.FAMILY,
        "multiplicity",
    )
    return tests, divisor


def assess(z, *, physical=False):
    terms, divisor = comparisons(z, physical=physical)
    decisions = trio_stats.evaluate(terms)
    groups = {}
    for key, t in decisions.items():
        name, metric = key.rsplit(".", 1)
        name = name.rsplit(".", 1)[0]
        groups.setdefault(name + "." + metric, []).append(t["pass"])
        t["divisor"] = divisor[key]
    return {
        "paired": {k: summarize(obs) for k, obs in z.items()},
        "tests": decisions,
        "families": {k: all(v) for k, v in groups.items()},
    }
