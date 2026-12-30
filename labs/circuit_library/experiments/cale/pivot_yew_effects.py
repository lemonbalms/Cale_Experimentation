"""Separate reciprocal endpoints, threshold crossings and readout interactions."""

from collections import defaultdict

import numpy as np

from experiments.cale import pivot_beech_effects as old
from experiments.cale import pivot_pine_report as pine
from experiments.cale import pivot_yew as p
from experiments.cale import pivot_yew_data as d
from experiments.cale.causal_stats import check


def compare(start, margins, nulls, valid):
    tests = {}
    for role in p.BRANCHES:
        tests[role] = {}
        for metric in ("margin", "win"):

            def val(a, metric=metric):
                return (a > 0).astype(float) if metric == "win" else a

            base = val(start)
            tests[role][metric] = old.contrasts(
                val(margins[role]) - base,
                {k: val(y) - base for k, y in nulls[role].items()},
                valid[role],
                p.FAMILY,
            )
            for other in ("sum", "mlp", "add"):
                if role == "both":
                    tests.setdefault("over_" + other, {})[metric] = old.contrasts(
                        val(margins["both"]) - val(margins[other]),
                        {},
                        all(valid.values()),
                        p.FAMILY,
                    )
    return tests


def events(original, start, scores):
    """The four contingency cells refer only to real losses that solo paths miss."""
    clean = original > 0
    at = start > 0
    a, b, c, z = [scores[k] > 0 for k in (*p.BRANCHES, "add")]
    lost = clean & ~at
    ready = lost & ~a & ~b

    def count(x):
        return int(x.sum())

    out = {k: pine.fx.transitions(original, start, m) for k, m in scores.items()}
    return {
        "arms": out,
        "neither": count(ready),
        "joint_only": count(ready & c),
        "also_add": count(ready & c & z),
        "joint_not_add": count(ready & c & ~z),
        "add_not_joint": count(ready & ~c & z),
        "both_miss": count(ready & ~c & ~z),
        "joint_extra": count(c & ~z),
        "add_extra": count(z & ~c),
        "changed": count(c != z),
        "margin_equal": count(scores["both"] == scores["add"]),
    }


def effects(original, start, origin, raw, answer, letter):
    margins = {k: d.margin(v, answer) for k, v in raw.items()}
    scores = events(original, start, margins)

    # Same rival for all four paths. This avoids mistaking a switch in the
    # strongest other token for a change in the A/C interaction.
    def gap(y):
        return (y[:, 2] - y[:, 0]) * (1 if letter == "C" else -1)

    values = {}
    for k, v in margins.items():
        values[k + ".margin"] = v - start
        values[k + ".win"] = (v > 0).astype(float) - (start > 0)
        values[k + ".lead"] = v
        values[k + ".pair"] = gap(raw[k]) - gap(origin)
    values["interaction"] = gap(raw["both"]) - gap(raw["add"])
    values["interaction_abs"] = np.abs(values["interaction"])
    values["competition"] = margins["both"] - margins["add"]
    values["difference"] = (margins["both"] > 0).astype(float) - (margins["add"] > 0)
    values["disagreement"] = np.abs(values["difference"])
    return scores, values, margins


def strata(clean, base, origin, final, step, letter, dose):
    opponent = 32 if letter == "C" else 34
    keep = (
        (clean > 0)
        & (base <= 0)
        & (origin[:, 5] == opponent)
        & (origin[:, 7] > origin[:, 8])
    )
    cells = defaultdict(list)
    for i in np.flatnonzero(keep):
        key = (int(np.floor(-base[i])), int(abs(step[i]) // 2) if dose == "axis" else 0)
        cells[key].append([float(final[i] > 0), float(-base[i]), float(abs(step[i]))])
    return dict(cells)


def match(cells):
    a, c = [cells[x] for x in "AC"]
    common = sorted(a.keys() & c.keys())
    weights = [min(len(a[k]), len(c[k])) for k in common]
    totals = {letter: sum(map(len, items.values())) for letter, items in cells.items()}
    n = sum(weights)
    out = {"eligible": totals, "bins": len(common), "n": n, "sparse": n < 16}
    if not n:
        return out
    means = {}
    for letter, items in cells.items():
        z = [np.mean(items[k], axis=0) for k in common]
        means[letter] = np.average(z, weights=weights, axis=0).tolist()
    gap = np.subtract(means["C"], means["A"])
    check(abs(gap[1]) < 1 and abs(gap[2]) < 2, "matched bin ranges")
    return {**out, "means": means, "gap": gap.tolist()}


def frame(jobs, i, dose, letter, context):
    native, answer, delta, checks = context
    j = "AC".index(letter)
    truth = answer[:, j]
    clean = d.margin(native[:, j], truth)
    tests, counts, values = {}, {}, {"clean": clean}
    root = ("probes", dose)
    for mode in p.CONTEXTS:
        side = j if mode == "insert" else 1 - j
        origin = native[:, side]
        start = d.margin(origin, truth)
        values[mode + ".base"] = start
        values[mode + ".step"] = delta[:, side]

        def col(*keys, side=side):
            return d.read(jobs, i, *root, *keys)[:, side]

        nulls = {
            k: {
                q + "." + s: d.margin(col("paths", k, q, s), truth)
                for q in ("input_null", "output_null")
                for s in p.SENSES
            }
            for k in p.BRANCHES
        }
        for mixer in p.MIXERS:
            raw = {k: col("mixers", mixer, k) for k in (*p.BRANCHES, "add")}
            rec, v, margins = effects(clean, start, origin, raw, truth, letter)
            label = mode + "." + mixer
            counts[label] = rec
            values.update({label + "." + k: y for k, y in v.items()})
            if mixer == "native":
                if mode == "restore":
                    cells = strata(
                        clean,
                        start,
                        origin,
                        margins["both"],
                        delta[:, side],
                        letter,
                        dose,
                    )
                tests.update(
                    {
                        mode + "." + k: t
                        for k, t in compare(
                            start, margins, nulls, checks["valid"]
                        ).items()
                    }
                )
    return {"comparisons": tests, "counts": counts}, values, cells
