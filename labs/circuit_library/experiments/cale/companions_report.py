"""Estimate BD loss holding peers fixed, diagnose numerical sensitivity separately."""

import json
from collections import Counter

import numpy as np

from experiments.cale import companions_plan as c
from experiments.cale import lab_plan, preflight
from experiments.cale import spacing_data as d
from experiments.cale.causal_stats import check
from experiments.cale.tandem_report import WIN


def verify(record):
    check(set(record) <= set("03"), "unknown endpoint")
    for item in record.values():
        check(0 <= item["layer"] < 40, "layer")
        trace = item["changed"]
        check(
            "out" in trace and "in" not in trace and set(trace) <= set(c.PROBES),
            "trace",
        )
        for stat in trace.values():
            pos = stat["positions"]
            check(
                pos
                and pos == sorted(set(pos))
                and min(pos) >= -95
                and max(pos) < 0
                and np.isfinite(stat["peak"])
                and stat["peak"] > 0,
                "difference",
            )


def half(root, seed):
    folder = root / c.p.SEEDS[seed]
    check(c.p.verify(folder) == seed, "seed")
    rows = c.p.generate(seed)
    stored = [None] * 48
    traces = [None] * 48
    hashes = []
    for job in range(3):
        ref = preflight.read(folder / f"plain-{job}.json")
        report = preflight.read(folder / f"companions-{job}.json")
        keys = c.contract(rows, ref, job)
        check(
            all(report[k] == v for k, v in keys.items())
            and lab_plan.digest(ref["input"]) == c.p.INPUTS[seed],
            "identity",
        )
        hashes.append(lab_plan.digest(report))
        for block, scores, rec in zip(
            keys["blocks"], report["scores"], report["first_change"], strict=True
        ):
            layout = c.layouts(rows, block)
            check(set(scores) == set(layout), "missing layout")
            for name, indices in layout.items():
                x = np.asarray(scores[name])
                check(
                    x.shape == (len(indices), 4) and np.isfinite(x).all(), "score shape"
                )
                if name in c.REPLAY:
                    check(
                        scores[name] == [ref["scores"][rows[i]["id"]] for i in indices],
                        "replay",
                    )
            verify(rec)
            for x in "03":
                if x not in rec:
                    check(
                        scores[x + "0"][0] == scores[x + "3"][0], "missing divergence"
                    )
            stored[block] = scores
            traces[block] = rec
    check(all(stored), "missing trials")
    return stored, traces, hashes


def diff(a, b):
    check(a.shape == b.shape and a.shape[-1] == 4, "unpaired scores")
    y = np.full(a.shape[:-1], 3)
    old = d.strength(a, y)
    new = d.strength(b, y)
    delta = new["margin"] - old["margin"]
    return {
        "n": y.size,
        "affected": int(np.any(a != b, axis=-1).sum()),
        "winner_change": int((old["win"] != new["win"]).sum()),
        "D_margin_change": float(delta.mean()),
        "absolute_D_margin_change": float(abs(delta).mean()),
        "maximum_score_difference": float(np.abs(a - b).max()),
    }


def analyze(z):
    check(set(z) == set(c.MODES), "modes")
    a = {
        "fixed0": np.stack([z[str(x) + "0"][:, 0] for x in range(4)], axis=1),
        "fixed3": np.stack([z[str(x) + "3"][:, 0] for x in range(4)], axis=1),
        "solo": np.stack([z[m][:, 0] for m in c.SOLO], axis=1),
        "mix": z["mix"][:, :4],
    }
    target = np.full((96, 4), 3)
    results = {}
    terms = {}
    perf = {}
    for name, values in a.items():
        perf[name] = s = d.strength(values, target)
        wins = s["win"]
        results[name] = {
            "counts": [np.bincount(v, minlength=5).tolist() for v in wins.T],
            "margin": s["margin"].mean(0).round(8).tolist(),
            "D_to_B": int(((wins[:, 0] == 3) & (wins[:, 3] == 1)).sum()),
            "both_singles_D": int(
                ((wins[:, :3] == 3).all(1) & (wins[:, 3] == 1)).sum()
            ),
        }
        terms["loss." + name + ".B"] = (wins[:, 3] == 1).astype(float) - (
            wins[:, 0] == 1
        )
        for metric in ("choice", "margin"):
            v = s[metric]
            for m in range(3):
                terms[f"loss.{name}.{metric}.{m}"] = v[:, m] - v[:, 3]
            terms[f"interaction.{name}.{metric}"] = (
                v[:, 1] + v[:, 2] - v[:, 0] - v[:, 3]
            )
    for metric in ("choice", "margin"):
        effect0 = perf["fixed0"][metric]
        effect3 = perf["fixed3"][metric]
        for x in (0, 3):
            peer = abs(effect0[:, x] - effect3[:, x])
            for y, v in ((0, effect0), (3, effect3)):
                terms[f"larger.{metric}.{x}.{y}"] = v[:, 0] - v[:, 3] - peer
    stats = d.tests(terms)
    verdict = {
        name: all(v["pass"] for key, v in stats.items() if key.startswith(name + "."))
        for name in ("loss", "interaction", "larger")
    }
    return {
        "presentations": results,
        "peer": {str(x): diff(a["fixed0"][:, x], a["fixed3"][:, x]) for x in (0, 3)},
        "reverse": diff(z["mix"], z["reverse"][:, ::-1]),
        "tests": stats,
        "verdict": verdict,
    }


def summarize(traces):
    check(len(traces) == 96, "size")
    out = {}
    for target in "03":
        values = [v[target] for v in traces if target in v]
        patterns = Counter(
            ",".join(k for k in c.PROBES if k in v["changed"]) for v in values
        )
        layers = Counter(str(v["layer"]) for v in values)
        out[target] = {
            "n": len(values),
            "layers": dict(sorted(layers.items())),
            "patterns": dict(sorted(patterns.items())),
            "position_count": {
                k: sum(
                    len(v["changed"][k]["positions"])
                    for v in values
                    if k in v["changed"]
                )
                for k in c.PROBES
            },
        }
    return out


def report(root=c.p.ROOT):
    original = preflight.read(root / "single-native.json")
    sections = {}
    for g, seeds in c.p.COHORTS.items():
        left, right = [half(root, s) for s in seeds]
        z = {name: np.array([v[name] for v in left[0] + right[0]]) for name in c.MODES}
        for i, mode in enumerate(c.REPLAY):
            counts = np.bincount(WIN(z[mode][:, 0]), minlength=5).tolist()
            check(
                counts == original[g]["diagnostic"]["conditions"]["BD"][i]["counts"],
                "changed cohort",
            )
        sections[g] = analyze(z) | {
            "divergence": summarize(left[1] + right[1]),
            "files": left[2] + right[2],
        }
    return {
        "plan": lab_plan.digest(c.RULES),
        "replicated": {
            name: all(s["verdict"][name] for s in sections.values())
            for name in ("loss", "interaction", "larger")
        },
        "studies": sections,
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
