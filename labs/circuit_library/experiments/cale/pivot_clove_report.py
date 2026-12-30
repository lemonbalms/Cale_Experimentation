"""Read off the two-head factorial, its matched controls and downstream path changes."""

import json

import numpy as np

from experiments.cale import pivot_clove as p
from experiments.cale import pivot_clove_data as data
from experiments.cale import pivot_mint_report as old
from experiments.cale.causal_stats import check
from experiments.cale.pivot_thyme_data import combine

CONDITIONS = tuple(k for k in p.MODES if "." not in k)


def targets(probe):
    if probe in ("h22", "near"):
        ctl = ("h21", "h23") if probe == "near" else ("h22.plus", "h22.minus")
        return ("ref", "h22", *ctl)
    prefix = probe[:-2]
    start, end = p.EDGES[probe[-2:]]
    return (
        prefix + start,
        p.BACKGROUND[prefix] if end == "full" else prefix + end,
        probe + ".plus",
        probe + ".minus",
    )


def effect(values, gates):
    result = {}
    fields = list(values["ref"])
    for name in p.PROBES:
        base, *variants = targets(name)
        for field in fields:
            result[name + "." + field] = np.stack(
                [values[k][field] - values[base][field] for k in variants], 1
            )
    for name, (a, b) in p.DIFFS.items():
        gates[name] = gates[a] and gates[b]
        for field in fields:
            key = "." + field
            result[name + key] = result[a + key] - result[b + key]
    return result


def paired(values, letters):
    out = {}
    for k in CONDITIONS:
        row = {}
        for route in p.ROUTES:

            def wins(tag, route=route):
                return np.stack(
                    [values[tag][c + "." + route + ".strict"] for c in letters], 1
                ).astype(bool)

            ref, now = wins("ref"), wins(k)
            row[route] = {
                "pairs": int(now.all(1).sum()),
                "lost": int((ref & ~now).sum()),
                "gained": int((~ref & now).sum()),
            }
        out[k] = row
    return out


def collect(rows, i):
    pair = p.PANELS[i // 4][:2]
    start = i // 4 * 96
    words = p.pairs()[start : start + 96]
    geom = {
        k: data.geometry([row["geometry"][k] for row in rows]) for k in data.GEOMETRY
    }
    values, results, signal, precision = {}, {}, {}, {}
    for mode in p.MODES:
        item, readings, proj = {}, {}, {}
        z = combine([np.asarray(row["signals"][mode]) for row in rows])
        for j, field in enumerate("PT"):
            item["signal." + field] = z[:, j, 1]
            norm, dot, move = z[:, j].sum(0)
            check(norm > 0, "signal norm")
            proj[field] = [float(dot / norm), float(np.sqrt(move / norm))]
        err = np.asarray([row["precision"][mode] for row in rows])
        precision[mode] = np.linalg.norm(err.reshape(-1, 2), axis=0).tolist()
        for route in p.ROUTES:
            obs = old.order([row["scores"][mode][route] for row in rows], words)
            for j, c in enumerate(pair):
                truth = (
                    np.full(96, ord(c) - 33)
                    if i % 2
                    else np.array([ord(a[0]) - 33 for a, b in words])
                )
                scored = old.measures(obs[:, j], c, truth)
                key = c + "." + route
                readings[key] = old.summary(scored)
                readings[key]["ties"] = int((obs[:, j, 7] == obs[:, j, 8]).sum())
                item[key + ".strict"] = scored[:, 0]
                item[key + ".gap"] = scored[:, 3]
                if route == "live":
                    item[key + ".margin"] = scored[:, 1]
        for c in pair:
            for name, (a, b) in p.STAGES.items():
                item[c + "." + name + ".gap"] = (
                    item[c + "." + a + ".gap"] - item[c + "." + b + ".gap"]
                )
        values[mode], results[mode], signal[mode] = item, readings, proj
    baseline = old.eligibility(
        {"lead": np.column_stack([values["ref"][c + ".live.margin"] for c in pair])}
    )
    gates = {
        k: bool(baseline["eligible"] and item["matched"]) for k, item in geom.items()
    }
    gates["near"] = bool(baseline["eligible"])
    scores = effect(values, gates)
    return scores, {
        "baseline": baseline,
        "gates": gates,
        "geometry": geom,
        "results": results,
        "signal": signal,
        "precision": precision,
        "paired": paired(values, pair),
    }


def main(root=p.ROOT):
    check(old.p.FAMILY == p.FAMILY, "same registered threshold")
    jobs, meta = data.load(root)
    frames, trials, panels, words = {}, {}, {}, {}
    weights = old.draws(p.SEED)
    for index, tag in enumerate(p.PANELS):
        for ci, word in enumerate(("copy", "report")):
            for j, cue in enumerate(("first", "last")):
                i = 4 * index + 2 * ci + j
                k = f"{tag}.{cue}.{word}"
                x, row = collect([job[i] for job in jobs], i)
                frames[k] = row
                trials[k] = old.test_effects(x, row["gates"], weights)
    for pair in ("AC", "BD"):
        for cue in ("first", "last"):
            key = pair + "." + cue
            for w in ("copy", "report"):
                panels[key + "." + w] = old.agree(
                    *(trials[f"{pair}{z}.{cue}.{w}"]["verdict"] for z in (1, 2))
                )
            words[key] = old.agree(panels[key + ".copy"], panels[key + ".report"])
    count = sum(len(z["labels"]) * 6 for z in trials.values())
    check(count == p.TAILS <= p.FAMILY, "family")
    return {
        **meta,
        "frames": frames,
        "trials": trials,
        "panels": panels,
        "words": words,
        "tails": count,
    }


if __name__ == "__main__":
    print(json.dumps(main(), allow_nan=False, separators=(",", ":")))
