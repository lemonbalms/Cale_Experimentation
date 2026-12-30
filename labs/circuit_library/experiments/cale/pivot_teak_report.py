"""Require independent wordings, panels and signed effects for path evidence."""

import json
from collections import defaultdict

from experiments.cale import pivot_teak as p
from experiments.cale import pivot_teak_effects as e
from experiments.cale.causal_stats import check
from experiments.cale.pivot_elm_report import tally
from experiments.cale.pivot_palm_report import replicated, summarize


def requirements(effects):
    active = set(effects)
    return {
        "products": [k for k in p.SETS if {k + ".open", k + ".block"} <= active],
        "act": [k for k in p.SETS if {k + ".act", k + ".actLast"} <= active],
        "up": [k for k in p.SETS if {k + ".up", k + ".upLast"} <= active],
        "weights": [
            k
            for k in p.SETS
            if {k + ".open", k + ".block", k + ".cut.change", k + ".cut.level"}
            <= active
        ],
        "projection": [
            k
            for k in p.SETS
            if {k + ".open", k + ".block", k + ".axis.change", k + ".axis.level"}
            <= active
        ],
    }


def main(root=p.ROOT):
    jobs, meta = e.data.load(root)
    groups, points = defaultdict(list), defaultdict(list)
    geometry, frames = {}, {}
    for i in range(8, 40):
        panel = p.PANELS[i // 8]
        verb, instruction, cue = p.FRAMES[i % 8]
        for background in p.contexts(i):
            key = f"{panel}.{verb}.{instruction}.{cue}.{background}"
            truth, ctx = e.data.geometry(jobs, i, background)
            geometry[key] = ctx
            for side, letter in enumerate(panel[:2]):
                outcome, traces = e.frame(
                    jobs, i, background, side, truth, ctx, meta["parameters"]
                )
                tag = f"{panel}.{letter}.{cue}.{background}"
                frames[key + "." + letter] = outcome
                groups[tag].append(outcome)
                points[tag].append(traces)
    count = tally(frames)
    check(count == 109728 <= p.FAMILY and len(frames) == 144, "tail inventory")
    passed = {
        k: e.paired.combine([r["comparisons"] for r in rows])
        for k, rows in groups.items()
    }
    repeated = {}
    for k in passed:
        panel, tag = k.split(".", 1)
        if panel.endswith("1"):
            repeated[tag] = replicated(
                [passed[panel[:2] + j + "." + tag] for j in ("1", "2")]
            )
    paths = {k: requirements(v["margin"]["pos"]) for k, v in repeated.items()}
    return {
        **meta,
        "count": count,
        "geometry": geometry,
        "frames": frames,
        "passed": passed,
        "repeated": repeated,
        "paths": paths,
        "intervals": {
            k: e.paired.intervals(rows, seed=p.SEED) for k, rows in points.items()
        },
        "behavior": {k: summarize(rows) for k, rows in groups.items()},
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
