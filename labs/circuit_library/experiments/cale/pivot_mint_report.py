"""Signed weight edits, coherent rotations and reciprocal paired readouts."""

import json

import numpy as np

from experiments.cale import pivot_mint as p
from experiments.cale import pivot_mint_data as data
from experiments.cale.causal_stats import check
from experiments.cale.pivot_alder_factor import tail
from experiments.cale.pivot_peach_report import draws
from experiments.cale.pivot_phrase_report import eligibility
from experiments.cale.pivot_thyme_data import combine

CONTEXTS = ("copy", "report", "difference")
CUES = ("first", "last")


def order(batch, words):
    z = combine([np.asarray(x).reshape(32, 2, -1) for x in batch])
    flip = [a[-1] > b[-1] for a, b in words]
    z[flip] = z[flip, ::-1]
    return z


def measures(y, letter, truth):
    ans = np.minimum(4, truth - 32)
    lead = y[np.arange(len(y)), ans] - np.where(y[:, 5] == truth, y[:, 8], y[:, 7])
    k = ord(letter) - 65
    target, partner = y[:, k], y[:, k ^ 2]
    peer = (y[:, 5] == 32 + (k ^ 2)) & (y[:, 7] > y[:, 8])
    check(np.array_equal(lead > 0, (y[:, 5] == truth) & (y[:, 7] > y[:, 8])), "winner")
    return np.stack((lead > 0, lead, peer, target - partner, target, partner), 1)


def control_names(name):
    if name == "near":
        return "h5", "h4", "h6"
    return ("h5" if name == "matrix" else name, name + ".plus", name + ".minus")


def effect(values):
    out = {}
    for probe in p.PROBES:
        tag, left, right = control_names(probe)
        origin = values[p.BASE[tag]]
        for label in origin:
            out[probe + "." + label] = np.stack(
                [values[k][label] - origin[label] for k in (tag, left, right)], 1
            )
    return out


def summary(a):
    return {
        k: (int(x.sum()) if k in ("strict", "peer") else float(x.mean()))
        for k, x in zip(p.METRICS, a.T, strict=True)
    }


def paired_counts(values, letters):
    """Descriptive same-stem counts. Never filter the registered tests on winners."""
    out = {}
    for mode in ("ref", *p.SITES):
        rows = {}
        for route in p.ROUTES:
            for field in ("strict", "peer"):
                key = f"{route}.{field}"
                both = np.stack(
                    [values[mode][c + "." + key] for c in letters], 1
                ).astype(bool)
                start = np.stack(
                    [values["ref"][c + "." + key] for c in letters], 1
                ).astype(bool)
                rows[key] = {
                    "pairs": int(both.all(1).sum()),
                    "lost": int((start & ~both).sum()),
                    "gained": int((~start & both).sum()),
                }
        out[mode] = rows
    return out


def collect(rows, i, matrix):
    letter = p.PANELS[i // 4][:2]
    words = p.pairs()[i // 4 * 96 : (i // 4 + 1) * 96]
    geom = {
        key: data.geometry([row["geometry"][key] for row in rows])
        for key in data.GEOMETRY
    }
    screens = {}
    for layer in ("36", "38"):
        totals = np.sum([row["screen"][layer] for row in rows], axis=(0, 2))
        check((totals[:, 0] > 0).all(), "screen reference")
        screens[layer] = {
            k: (x[1:] / x[0]).tolist() for k, x in zip("PT", totals, strict=True)
        }
    values = {}
    results = {}
    signal = {}
    for mode in p.MODES:
        item = {}
        z = combine([np.asarray(row["signals"][mode]) for row in rows])
        signal[mode] = {}
        for j, s in enumerate("PT"):
            item["signal." + s] = z[:, j, 1]
            norm, dot, delta = z[:, j].sum(0)
            signal[mode][s] = [float(dot / norm), float(np.sqrt(delta / norm))]
        result = {}
        for route in p.ROUTES:
            obs = order([row["scores"][mode][route] for row in rows], words)
            for j, c in enumerate(letter):
                truth = (
                    np.full(96, ord(c) - 33)
                    if i % 2
                    else np.array([ord(a[0]) - 33 for a, _ in words])
                )
                scored = measures(obs[:, j], c, truth)
                label = c + "." + route
                result[label] = summary(scored)
                result[label]["ties"] = int((obs[:, j, 7] == obs[:, j, 8]).sum())
                for name, x in zip(p.METRICS, scored.T, strict=True):
                    item[label + "." + name] = x
        results[mode] = result
        values[mode] = item
    baseline = eligibility(
        {"lead": np.column_stack([values["ref"][c + ".live.margin"] for c in letter])}
    )
    gates = {k: bool(baseline["eligible"] and v["matched"]) for k, v in geom.items()}
    gates["matrix"] &= matrix["matched"]
    gates["near"] = bool(baseline["eligible"])
    return effect(values), {
        "geometry": geom,
        "screen": screens,
        "gates": gates,
        "baseline": baseline,
        "signal": signal,
        "results": results,
        "paired_counts": paired_counts(values, letter),
    }


def directional(z, allowed):
    x = z[:, :, :1] - np.concatenate((np.zeros_like(z[:, :, :1]), abs(z[:, :, 1:])), 2)
    yes = (x > 0).sum(0)
    no = (x < 0).sum(0)
    weakest = np.sign(x).reshape(4, 24, -1, 3).sum(1).min(0)
    pv = np.array(
        [tail(int(a), int(b)) for a, b in zip(yes.flat, no.flat, strict=True)]
    ).reshape(yes.shape)
    valid = allowed & (weakest > 0).all(1) & (pv < 0.025 / p.FAMILY).all(1)
    return {
        "yes": yes.tolist(),
        "no": no.tolist(),
        "min": weakest.astype(int).tolist(),
        "p": pv.tolist(),
        "pass": valid.tolist(),
    }


def test_effects(items, gates, weights):
    labels = sorted(items)
    a = np.stack([items[name] for name in labels], 1)
    allow = np.array([gates[k.split(".")[0]] for k in labels], bool)
    tests = [directional(x, allow) for x in (a, -a)]
    verdict = np.array(tests[0]["pass"], int) - np.array(tests[1]["pass"], int)
    ci = np.quantile(weights @ a[:, :, 0] / 96, [0.025, 0.975], axis=0)
    return {
        "labels": labels,
        "tests": tests,
        "mean": a.mean(0).tolist(),
        "interval": ci.tolist(),
        "verdict": dict(zip(labels, verdict.tolist(), strict=True)),
    }


def agree(a, b):
    check(a.keys() == b.keys(), "same estimands")
    return {k: v if b[k] == v else 0 for k, v in a.items()}


def main(root=p.ROOT):
    jobs, meta = data.load(root)
    weights = draws(p.SEED)
    frames = {}
    trials = {}
    for panel, label in enumerate(p.PANELS):
        for j, cue in enumerate(CUES):
            stored = []
            for offset, context in enumerate(CONTEXTS[:2]):
                i = 4 * panel + 2 * offset + j
                a, row = collect([job[i] for job in jobs], i, meta["matrix"])
                key = f"{label}.{cue}.{context}"
                frames[key] = row
                trials[key] = test_effects(a, row["gates"], weights)
                stored.append((a, row["gates"]))
            (copy, gc), (report, gr) = stored
            diff = {k: report[k] - copy[k] for k in report}
            gates = {k: gr[k] and gc[k] for k in gr}
            trials[label + "." + cue + ".difference"] = test_effects(
                diff, gates, weights
            )
    panels = {}
    words = {}
    for pair in ("AC", "BD"):
        for cue in CUES:
            name = pair + "." + cue
            for context in CONTEXTS:
                panels[name + "." + context] = agree(
                    *(trials[f"{pair}{z}.{cue}.{context}"]["verdict"] for z in (1, 2))
                )
            words[name] = agree(panels[name + ".copy"], panels[name + ".report"])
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
