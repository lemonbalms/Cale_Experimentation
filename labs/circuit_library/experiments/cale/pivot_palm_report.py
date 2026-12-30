"""Keep independent panels separate and require agreement on every wording."""

import json
from collections import defaultdict

from experiments.cale import pivot_palm as p
from experiments.cale import pivot_palm_effects as e
from experiments.cale.causal_stats import check
from experiments.cale.pivot_elm_report import tally


def summarize(rows):
    return {
        k: {m: sum(r["behavior"][k][m] for r in rows) for m in counts}
        for k, counts in rows[0]["behavior"].items()
    }


def replicated(panels):
    check(len(panels) == 2, "two independent panels")
    return {
        metric: {
            sign: [k for k in panels[0] if all(r[k][metric][sign] for r in panels)]
            for sign in ("pos", "neg")
        }
        for metric in p.METRICS
    }


def main(root=p.ROOT):
    jobs, meta = e.data.load(root)
    geometry, frames = {}, {}
    groups, points = defaultdict(list), defaultdict(list)
    for i in range(8, 24):
        panel = p.PANELS[i // 8]
        verb, instruction, cue = p.FRAMES[i % 8]
        key = f"{panel}.{verb}.{instruction}.{cue}"
        answer, ctx = e.data.context(jobs, i)
        geometry[key] = ctx
        for letter in "AC":
            tag = f"{panel}.{letter}.{cue}"
            frame, traces = e.evaluate(jobs, i, letter, answer, ctx, meta["parameters"])
            frames[key + "." + letter] = frame
            groups[tag].append(frame)
            points[tag].append(traces)
    count = tally(frames)
    check(count == 31680 <= p.FAMILY and len(frames) == 32, "tail inventory")
    passed = {
        k: e.paired.combine([r["tests_by_arm"] for r in rows])
        for k, rows in groups.items()
    }
    repeated = {
        k: replicated([passed[f"{panel}.{k}"] for panel in p.PANELS[1:]])
        for k in ("A.last", "C.last", "A.first", "C.first")
    }
    return {
        **meta,
        "count": count,
        "frames": frames,
        "geometry": geometry,
        "passed": passed,
        "repeated": repeated,
        "intervals": {
            k: e.paired.intervals(rows, seed=p.SEED) for k, rows in points.items()
        },
        "behavior": {k: summarize(rows) for k, rows in groups.items()},
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
