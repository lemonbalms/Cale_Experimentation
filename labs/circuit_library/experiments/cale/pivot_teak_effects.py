"""Estimate opening, completion, input operands and weight changes per list."""

import numpy as np

from experiments.cale import pivot_beech_effects as paired
from experiments.cale import pivot_teak as p
from experiments.cale import pivot_teak_data as data
from experiments.cale.causal_stats import check


def metrics(raw, truth, letter):
    lead = data.margin(raw, truth)
    col = ord(letter) - 65
    return np.stack((raw[:, col] - raw[:, col ^ 2], lead, (lead > 0).astype(float)), 1)


def counts(a, b):
    x, y = a[:, 2] > 0, b[:, 2] > 0
    return {
        "before": int(x.sum()),
        "after": int(y.sum()),
        "lost": int((x & ~y).sum()),
        "gained": int((~x & y).sum()),
        "ties": int((b[:, 1] == 0).sum()),
    }


def measure(get, ctx, params):
    v = {k: get("scores", k) for k in sorted(data.SCORES)}
    series, behavior, comparisons = {}, {}, {}
    table = {}

    def store(key, values):
        for j, name in enumerate(p.METRICS):
            series[key + "." + name] = values[:, j]

    def contrast(name, before, after):
        nulls = {s: get("controls", name, s) - before for s in p.NULLS}
        table[name] = after - before, nulls, ctx["controls"][name]["matched"]
        behavior[name] = counts(before, after)

    store("start", v["start"])
    store("end", v["end"])
    contrast("full", v["start"], v["end"])
    for k in p.SETS:

        def state(name, k=k):
            return v[name if name in ("start", "end") else k + "." + name]

        for key, (a, b) in p.EDGES.items():
            contrast(k + "." + key, state(a), state(b))
        for kind in p.EDITS:
            key = k + "." + kind
            effects = {"level": {}, "change": {}}
            for arm in ("edit", *p.NULLS):

                def read(which, arm=arm, key=key):
                    return get("weights", key + "." + arm, which)

                a, b = read("start"), read("end")
                effects["level"][arm] = v["end"] - b
                effects["change"][arm] = (v["end"] - v["start"]) - (b - a)
                if arm == "edit":
                    store(key + ".startShift", a - v["start"])
                    store(key + ".endShift", b - v["end"])
                    behavior[key + ".level"] = counts(v["end"], b)
                    behavior[key + ".edited"] = counts(a, b)
                    behavior[key + ".start"] = counts(v["start"], a)
            for label, arms in effects.items():
                table[key + "." + label] = (
                    arms["edit"],
                    {s: arms[s] for s in p.NULLS},
                    params[key]["valid"],
                )
    for name, (x, nulls, ok) in table.items():
        group, _, label = name.partition(".")
        if group == "eight" and label in p.COMPETE:
            matched, _, matched_valid = table["match." + label]
            nulls["matched"] = matched
            ok = ok and matched_valid
        store(name, x)
        comparisons[name] = {
            m: paired.contrasts(
                x[:, j],
                {h: y[:, j] for h, y in nulls.items()},
                ctx["valid"] and ok,
                p.FAMILY,
            )
            for j, m in enumerate(p.METRICS)
        }
    check(len(comparisons) == 41, "contrast inventory")
    return {"comparisons": comparisons, "behavior": behavior}, series


def frame(jobs, i, background, index, truth, ctx, params):
    letter = p.PANELS[i // 8][index]

    def get(*path):
        raw = data.read(jobs, i, "contexts", background, *path)[:, index]
        return metrics(raw, truth[:, index], letter)

    return measure(get, ctx, params)
