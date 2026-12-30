"""Test realized path changes separately from damage to a native answer."""

from math import comb

import numpy as np

from experiments.cale import pivot_beech_effects as paired
from experiments.cale import pivot_palm as p
from experiments.cale import pivot_palm_data as data
from experiments.cale.causal_stats import check


def shapley(grid):
    check(set(grid) == set(range(32)), "complete grid")
    parts = {}
    for key, bit in list(p.MASKS.items())[:5]:
        parts[key] = sum(
            (grid[i | bit] - grid[i]) / (5 * comb(4, i.bit_count()))
            for i in range(32)
            if not (bit & i)
        )
    check(
        np.allclose(sum(parts.values()), grid[31] - grid[0], atol=1e-10, rtol=0),
        "efficiency",
    )
    return parts


def metrics(a, answer, letter):
    lead = data.y.margin(a, answer)
    return np.stack(
        [(a[:, 0] - a[:, 2]) * (1 if letter == "A" else -1), lead, lead > 0], 1
    )


def counts(before, after):
    a, b = before[:, 2] > 0, after[:, 2] > 0
    return {
        "before": int(a.sum()),
        "after": int(b.sum()),
        "lost": int((a & ~b).sum()),
        "gained": int((~a & b).sum()),
        "ties": int((after[:, 1] == 0).sum()),
    }


def evaluate(jobs, i, letter, answer, ctx, params):
    side = int(letter == "C")
    truth = answer[:, side]

    def values(*path, native=False):
        x = data.read(jobs, i, *path)
        return metrics(x[:, side if native else 1 - side], truth, letter)

    results, series, behavior = {}, {}, {}

    def add(name, delta):
        for j, metric in enumerate(p.METRICS):
            series[f"{name}.{metric}"] = delta[:, j]

    def test(name, delta, controls, valid):
        add(name, delta)
        results[name] = {
            m: paired.contrasts(
                delta[:, j],
                {k: a[:, j] for k, a in controls.items()},
                ctx["valid"] and valid,
                p.FAMILY,
            )
            for j, m in enumerate(p.METRICS)
        }

    for direct in p.DIRECT:
        g = {m: values("grid", direct, "scores", str(m)) for m in range(32)}
        behavior[direct] = counts(g[0], g[31])
        for k, v in shapley(g).items():
            add(f"{direct}.share.{k}", v)
        for k, (a, b) in p.PATHS.items():
            label = f"{direct}.{k}"
            nulls = {
                s: values("grid", direct, "controls", k, s) - g[a] for s in paired.NULLS
            }
            test(label, g[b] - g[a], nulls, ctx["paths"][label]["matched"])
            behavior[label] = counts(g[a], g[b])
        for bank in p.BANKS:
            valid = params[bank]["valid"]
            effects = {"change": {}, "level": {}}
            for arm in p.EDITS:
                a, b = [values("edits", f"{direct}.{j}.{bank}.{arm}") for j in (0, 1)]
                effects["level"][arm] = g[31] - b
                effects["change"][arm] = (g[31] - g[0]) - (b - a)
                if arm == "cut":
                    behavior[f"{direct}.level.{bank}"] = counts(g[31], b)
                    behavior[f"{direct}.edited.{bank}"] = counts(a, b)
            for k, row in effects.items():
                test(
                    f"{direct}.{k}.{bank}",
                    row["cut"],
                    {s: row[s] for s in paired.NULLS},
                    valid,
                )

    host = values("native", native=True)
    for bank in p.BANKS:
        edited = {
            arm: values("edits", f"held.0.{bank}.{arm}", native=True) for arm in p.EDITS
        }
        label = "native." + bank
        test(
            label,
            host - edited["cut"],
            {s: host - edited[s] for s in paired.NULLS},
            params[bank]["valid"],
        )
        behavior[label] = counts(host, edited["cut"])
    check(len(results) == 55, "55 contrasts")
    return {"tests_by_arm": results, "behavior": behavior}, series
