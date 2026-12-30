"""Report exact decoder replay separately from causal and task-level effects."""

import json
from collections import defaultdict

from experiments.cale import pivot_olive as p
from experiments.cale import pivot_olive_data as data
from experiments.cale import pivot_teak_effects as prev
from experiments.cale.causal_stats import check
from experiments.cale.pivot_elm_report import tally
from experiments.cale.pivot_palm_report import replicated, summarize

paired = prev.paired


def compare(table, valid):
    comparisons = {}
    for name, (delta, nulls, ok) in table.items():
        group, _, edge = name.partition(".")
        if group in data.UNITS:
            matched, _, gm = table[group + "match." + edge]
            ok = ok and gm
            nulls = {**nulls, "matched": matched}
        comparisons[name] = {
            m: paired.contrasts(
                delta[:, j],
                {s: v[:, j] for s, v in nulls.items()},
                valid and ok,
                p.FAMILY,
            )
            for j, m in enumerate(p.METRICS)
        }
        if group not in data.UNITS:
            continue
        other = "BD" if group == "AC" else "AC"
        rival, _, go = table[other + "." + edge]
        enough = bool(valid and ok and go and table[other + "match." + edge][2])
        label = group + ".cross." + edge
        comparisons[label] = {}
        for j, m in enumerate(p.METRICS):
            votes = {
                s: paired.sign(direction * delta[:, j] - abs(rival[:, j]), p.FAMILY)
                for s, direction in paired.DIRECTIONS.items()
            }
            own = comparisons[name][m]
            comparisons[label][m] = {
                "valid": enough,
                "mean": own["mean"],
                "rival_mae": float(abs(rival[:, j]).mean()),
                "tests": votes,
                "verdict": {
                    s: enough and own["verdict"][s] and v["pass"]
                    for s, v in votes.items()
                },
            }
    return comparisons


def measure(get, ctx):
    scores = {name: get("values", name) for name in data.SCORES}
    table, series, behavior = {}, {}, {}
    for key in ("start", "end"):
        for j, m in enumerate(p.METRICS):
            series[key + "." + m] = scores[key][:, j]
    for name, (lo, hi) in data.EDGES.items():
        left, right = scores[lo], scores[hi]
        nulls = {s: get("controls", name, s) - left for s in p.NULLS}
        delta = right - left
        table[name] = (delta, nulls, ctx["controls"][name]["matched"])
        behavior[name] = prev.counts(left, right)
        for j, m in enumerate(p.METRICS):
            series[name + "." + m] = delta[:, j]
    comparisons = compare(table, ctx["baseline"]["eligible"])
    return {"comparisons": comparisons, "behavior": behavior}, series


def frame(jobs, i, side, truth, ctx):
    letter = p.PANELS[i // 8][side]

    def get(*path):
        return prev.metrics(data.read(jobs, i, *path)[:, side], truth[:, side], letter)

    return measure(get, ctx)


def mount_summary(rows):
    out = {}
    for unit in data.UNITS:
        out[unit] = {}
        for mode in p.MOUNTS:
            records = [r["mounts"][unit][mode] for r in rows]
            out[unit][mode] = {
                "rows": sum(len(v["scores"]) for v in records),
                **{
                    k: sum(sum(v[k]) for v in records)
                    for k in ("states", "last", "scores", "changed")
                },
                "error": max(max(v["error"]) for v in records),
            }
    return out


def main(root=p.ROOT):
    jobs, meta = data.load(root)
    groups, points = defaultdict(list), defaultdict(list)
    geometry, frames = {}, {}
    parts = defaultdict(list)
    for i in range(8, 40):
        panel = p.PANELS[i // 8]
        verb, instruction, cue = p.FRAMES[i % 8]
        key = f"{panel}.{verb}.{instruction}.{cue}"
        truth, ctx = data.geometry(jobs, i)
        geometry[key] = ctx
        parts[panel + "." + cue].extend(job[i] for job in jobs)
        for side, letter in enumerate(panel[:2]):
            outcome, traces = frame(jobs, i, side, truth, ctx)
            tag = f"{panel}.{letter}.{cue}"
            frames[key + "." + letter] = outcome
            groups[tag].append(outcome)
            points[tag].append(traces)
    count = tally(frames)
    check(count == 61056 <= p.FAMILY and len(frames) == 64, "tail inventory")
    passed = {
        k: paired.combine([r["comparisons"] for r in rows])
        for k, rows in groups.items()
    }
    repeated = {}
    for k in passed:
        panel, tag = k.split(".", 1)
        if panel.endswith("1"):
            repeated[tag] = replicated(
                [passed[panel[:2] + j + "." + tag] for j in ("1", "2")]
            )
    return {
        **meta,
        "count": count,
        "mounts": mount_summary([r for rows in parts.values() for r in rows]),
        "byPanel": {k: mount_summary(v) for k, v in parts.items()},
        "geometry": geometry,
        "frames": frames,
        "passed": passed,
        "repeated": repeated,
        "intervals": {
            k: paired.intervals(rows, seed=p.SEED) for k, rows in points.items()
        },
        "behavior": {k: summarize(rows) for k, rows in groups.items()},
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
