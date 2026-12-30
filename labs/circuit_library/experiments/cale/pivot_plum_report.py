"""Partition all-four restoration into singleton, interaction and readout terms."""

import json
from collections import defaultdict

import numpy as np

from experiments.cale import pivot_beech_effects as paired
from experiments.cale import pivot_plum as p
from experiments.cale import pivot_plum_data as data
from experiments.cale.causal_stats import check
from experiments.cale.pivot_elm_report import tally
from experiments.cale.pivot_palm_report import summarize

SINGLE = tuple("m" + str(v) for v in p.SINGLES)


def partition(changes):
    # Unique additive decomposition on the Boolean lattice. Higher-order terms
    # are descriptive. No selection of one subset as a discovered circuit.
    components = {0: np.zeros_like(changes["m15"])}
    by_size = {}
    for mask in range(1, 16):
        value = changes[f"m{mask}"]
        lower = sum(v for k, v in components.items() if k & mask == k)
        components[mask] = value - lower
        label = "order" + str(mask.bit_count())
        by_size[label] = by_size.get(label, 0) + components[mask]
    check(
        np.allclose(sum(by_size.values()), changes["m15"], atol=1e-9, rtol=0),
        "subset closure",
    )
    return by_size


def counts(a, b):
    before, after = a[:, 3] > 0, b[:, 3] > 0
    return {
        "before": int(before.sum()),
        "after": int(after.sum()),
        "lost": int((before & ~after).sum()),
        "gained": int((after & ~before).sum()),
    }


def measure(get, ctx):
    v = {k: get("scores", k) for k in ("host", *data.EDGES)}
    baseline = ctx["baseline"]["eligible"]
    changes, comparisons, behavior, series, nulls = {}, {}, {}, {}, {}
    good = {k: v["matched"] for k, v in ctx["controls"].items()}

    def save(k, x):
        for j, m in enumerate(p.METRICS):
            series[k + "." + m] = x[:, j]

    def test(k, delta, controls, ok):
        save(k, delta)
        changes[k], nulls[k] = delta, controls
        comparisons[k] = {
            m: paired.contrasts(
                delta[:, j],
                {s: v[:, j] for s, v in controls.items()},
                ok and baseline,
                p.FAMILY,
            )
            for j, m in enumerate(p.METRICS)
        }

    save("host", v["host"])
    for name in data.EDGES:
        a, b = (v[name], v["host"]) if name in p.PATHS else (v["m15"], v[name])
        test(
            name, b - a, {s: get("controls", name, s) - a for s in p.NULLS}, good[name]
        )
        behavior[name] = counts(a, b)
    terms = partition(changes)
    for k, values in terms.items():
        save(k, values)
    excess = changes["m15"] - terms["order1"]
    rotations = {s: nulls["m15"][s] - sum(nulls[k][s] for k in SINGLE) for s in p.NULLS}
    test("excess", excess, rotations, all(good[k] for k in ("m15", *SINGLE)))
    previous = np.zeros_like(excess)
    for k in p.CUTS:
        term = changes[k] - previous
        test("step." + k, term, {}, True)
        previous = changes[k]
    save("remainder", excess - previous)
    check(
        np.allclose(
            sum(changes["step." + k] for k in p.CUTS) + excess - previous,
            excess,
            atol=1e-10,
            rtol=0,
        ),
        "serial closure",
    )
    # A frozen alternative isolates movements of the decision boundary.
    series["competitor.excess"] = excess[:, 2] - excess[:, 1]
    series["competitor.joint"] = changes["m15"][:, 2] - changes["m15"][:, 1]
    return {"comparisons": comparisons, "behavior": behavior}, series


def frame(jobs, i, group, side, truth, ctx):
    letter = p.PANELS[i // 8][side]

    def get(*path):
        raw = data.read(jobs, i, "routes", group, *path)[:, side]
        return data.metrics(raw, truth[:, side], letter)

    return measure(get, ctx)


def departure(jobs, i, group):
    return {
        mode: {
            k: data.read(jobs, i, "routes", group, "geometry", mode, k) for k in layers
        }
        for mode, layers in data.LEVELS.items()
    }


def profile(samples):
    check(len(samples) == 4, "all wordings")
    out = {}
    for mode, stages in data.LEVELS.items():
        out[mode] = {}
        for k in stages:
            d = np.stack([s[mode][k] for s in samples])
            check(d.shape == (4, 96, len(data.MULTI), 3), "paired distances")
            totals = np.sqrt(np.mean(d**2, axis=(0, 1)))
            out[mode][k] = {}
            for mask, (change, error, rounding) in zip(data.MULTI, totals, strict=True):
                out[mode][k][str(mask)] = {
                    "change": float(change),
                    "departure": float(error),
                    "round": float(rounding),
                    "ratio": float(error / change) if change else None,
                }
    return out


def replicated(panels):
    check(len(panels) == 2, "independent replication")
    return {
        m: {
            sign: [k for k in panels[0] if all(v[k][m][sign] for v in panels)]
            for sign in paired.DIRECTIONS
        }
        for m in p.METRICS
    }


def main(root=p.ROOT):
    jobs, meta = data.load(root)
    groups, points, norms = (defaultdict(list) for _ in range(3))
    checks, frames = {}, {}
    for i in range(32):
        panel = p.PANELS[i // 8]
        verb, instruction, cue = p.FRAMES[i % 8]
        for group in p.GROUPS:
            key = f"{panel}.{verb}.{instruction}.{cue}.{group}"
            truth, ctx = data.context(jobs, i, group)
            checks[key] = ctx
            geometry = departure(jobs, i, group)
            for side, letter in enumerate(panel[:2]):
                tag = f"{panel}.{letter}.{cue}.{group}"
                result, series = frame(jobs, i, group, side, truth, ctx)
                points[tag].append(series)
                groups[tag].append(result)
                frames[key + "." + letter] = result
                norms[tag].append(
                    {
                        k: {level: x[:, side] for level, x in v.items()}
                        for k, v in geometry.items()
                    }
                )
    count = tally(frames)
    check(len(frames) == 128 and count == 106496 <= p.FAMILY, "test family")
    passed = {
        k: paired.combine([r["comparisons"] for r in v]) for k, v in groups.items()
    }
    repeated = {}
    for k in passed:
        panel, tag = k.split(".", 1)
        if panel.endswith("1"):
            repeated[tag] = replicated(
                [passed[panel[:2] + n + "." + tag] for n in "12"]
            )
    return {
        **meta,
        "count": count,
        "checks": checks,
        "frames": frames,
        "passed": passed,
        "repeated": repeated,
        "profile": {k: profile(v) for k, v in norms.items()},
        "intervals": {k: paired.intervals(v, seed=p.SEED) for k, v in points.items()},
        "behavior": {k: summarize(v) for k, v in groups.items()},
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
