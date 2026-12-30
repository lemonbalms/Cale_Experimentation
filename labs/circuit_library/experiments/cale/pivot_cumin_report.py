"""Estimate within-edge changes, conditional paths and held-out replication."""

import json

import numpy as np

from experiments.cale import pivot_cumin as p
from experiments.cale import pivot_cumin_data as data
from experiments.cale import pivot_mint_report as old
from experiments.cale.causal_stats import check

# Five endpoint measurements, plus absolute dominance defined only on paired differences.
ENDPOINT = ("gap", "target", "partner", "strict", "margin")
EARLY = {"h22": ("h22", "h22.plus", "h22.minus"), "near": ("h22", "h21", "h23")}
REQUIRE = {
    "total": (),
    "common": ("common",),
    "split": ("split",),
    "both": ("both",),
    "givenCommon": ("common", "both"),
    "givenSplit": ("split", "both"),
    "interaction": p.P_EDITS,
}


def columns(y, words, letters, last):
    z = old.order(y, words)
    first = np.array([ord(a[0]) - 33 for a, b in words])
    numbers = []
    for j, c in enumerate(letters):
        truth = np.full(96, ord(c) - 33) if last else first
        a = old.measures(z[:, j], c, truth)
        numbers.append(a[:, [3, 4, 5, 0, 1]])
    return np.stack(numbers, 1)


def describe(v, ref, letters):
    base = ref[:, :, 3].astype(bool)
    win = v[:, :, 3].astype(bool)
    return {
        "pairs": int(win.all(1).sum()),
        "gained": int((~base & win).sum()),
        "lost": int((base & ~win).sum()),
        **{
            c: {
                k: (int(x.sum()) if k == "strict" else float(x.mean()))
                for k, x in zip(ENDPOINT, v[:, j].T, strict=True)
            }
            for j, c in enumerate(letters)
        },
    }


def expert_scores(z, clamp):
    result = {name: z[a] - z[b] for name, (a, b) in p.FACTORS.items()}
    result["native"] = result["total"] - clamp
    for channel in p.CHANNELS:
        j = str(channel)
        result["without" + j] = z[j + "after"] - z[j + "before"]
        result["need" + j] = result["value11"] - result["without" + j]
        result["only" + j] = z[j + "one"] - z["101"]
    result["specific"] = result["need116"] - result["need129"]
    check(set(result) == set(p.EXPERT), "late coverage")
    return result


def early_scores(z, base, ref):
    common, split, both = [z[k] for k in p.P_EDITS]
    return {
        "total": base - ref,
        "common": common - base,
        "split": split - base,
        "both": both - base,
        "givenCommon": both - common,
        "givenSplit": both - split,
        "interaction": both - common - split + base,
    }


def effects(items, arm, scores, letters):
    for k in scores[0]:
        s = np.stack([v[k] for v in scores], -1)
        for j, c in enumerate(letters):
            key = f"{arm}.{k}.{c}." if k else f"{arm}.{c}."
            for index, name in enumerate(ENDPOINT):
                items[key + name] = s[:, j, index]
            items[key + "dominance"] = abs(s[:, j, 2]) - abs(s[:, j, 1])


def diagnostic(values):
    # Work by worker and end, so the smaller control cases cannot disappear into a pooled mean.
    h, y, err, n = values.T
    demand = np.linalg.norm(h)
    size = np.sqrt(n.sum())
    check(demand > 0 and size > 0, "measured correction")
    return (
        np.linalg.norm(h - y) / demand,
        np.linalg.norm(err) / demand,
        (h @ y) / (demand * size),
    )


def fidelity(rows, words, mode, kind):
    samples = []
    for j, r in enumerate(rows):
        raw = np.array(r["precision"][mode][kind], float)
        mask = np.array([w[-1] in "AB" for pair in words[j::3] for w in pair])
        samples.extend(diagnostic(raw[m]) for m in (mask, ~mask))
    err, cast, cos = np.asarray(samples).T
    return {
        "max": float(err.max()),
        "cast": float(cast.max()),
        "cos": float(cos.min()),
        "good": bool(err.max() <= 0.02),
    }


def collect(rows, i):
    panel = p.PANELS[i // 4]
    letters = panel[:2]
    start = 96 * (i // 4)
    words = p.pairs()[start : start + 96]

    def measure(*path):
        z = rows
        for k in path:
            z = [r[k] for r in z]
        return columns(z, words, letters, i % 2)

    live = {k: measure("live", k) for k in p.MODES}
    ref = live["ref"]
    baseline = old.eligibility({"lead": ref[:, :, 4]})
    ok = bool(baseline["eligible"])
    geom = {k: data.geometry([r["geometry"][k] for r in rows]) for k in data.GEOMETRY}
    clamp = {k: measure("fixed", k) for k in data.ENDPOINTS}
    gates = {}
    items = {}
    cube = {}
    for key, (origin, dest) in p.EDGES.items():
        gates[key] = ok and geom[key]["matched"]
        contrasts = []
        for arm in data.targets(key):
            z = {k: measure("crossed", key, arm, k) for k in data.CROSSED}
            contrasts.append(expert_scores(z, clamp[arm] - clamp[origin]))
            if arm == dest:
                cube[key] = {k: describe(a, ref, letters) for k, a in z.items()}
        effects(items, key, contrasts, letters)
    adjusted = {}
    accuracy = {}
    signal = {}
    changes = {}

    def positions(k):
        return old.combine([np.array(r["positions"][k]).reshape(32, 2) for r in rows])

    original = positions("ref")
    difference = original[:, 0] - original[:, 1]
    energy = difference @ difference
    check(energy > 0, "P energy")
    for mode in data.SOURCES:
        curr = positions(mode)
        delta = original - curr
        common = delta.mean(1)
        split = (delta[:, 0] - delta[:, 1]) / 2
        signed = -2 * difference * split
        signal[mode] = {
            "projection": float(signed.sum() / energy),
            "common": float(np.mean(common**2)),
            "split": float(np.mean(split**2)),
        }
        changes[mode] = (signed, split**2 - common**2)
        accuracy[mode] = {k: fidelity(rows, words, mode, k) for k in p.P_EDITS}
        adjusted[mode] = {k: measure("early", mode, k) for k in p.P_EDITS}
    # The threshold must depend on the particular P restoration under test.
    for name, arms in EARLY.items():
        base_gate = ok and (name == "near" or geom["h22"]["matched"])
        gates[name] = base_gate
        eff = [early_scores(adjusted[z], live[z], ref) for z in arms]
        for kind, need in REQUIRE.items():
            prefix = name + "_" + kind
            gates[prefix] = base_gate and all(
                accuracy[z][k]["good"] for z in arms for k in need
            )
            effects(items, prefix, [{"": v[kind]} for v in eff], letters)
        for j, label in enumerate(("projection", "energy")):
            items[name + "." + label] = np.stack([changes[z][j] for z in arms], 1)
    return items, {
        "baseline": baseline,
        "geometry": geom,
        "gates": gates,
        "accuracy": accuracy,
        "signal": signal,
        "live": {k: describe(v, ref, letters) for k, v in live.items()},
        "reset": {
            k: {j: describe(x, ref, letters) for j, x in v.items()}
            for k, v in adjusted.items()
        },
        "cube": cube,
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
