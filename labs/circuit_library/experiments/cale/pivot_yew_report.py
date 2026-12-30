"""Report changes for each held-out panel without treating prompt repeats as IID."""

import json
from collections import defaultdict

from experiments.cale import pivot_yew as p
from experiments.cale import pivot_yew_effects as e
from experiments.cale.causal_stats import check


def total(rows):
    first = rows[0]
    if isinstance(first, dict):
        return {k: total([r[k] for r in rows]) for k in first}
    if isinstance(first, list):
        return [sum(col) for col in zip(*rows, strict=True)]
    return sum(rows)


def summarize(rows):
    check(len(rows) == 4, "four wordings")
    out = total([r["counts"] for r in rows])
    for y in out.values():
        check(
            y["joint_only"] == y["also_add"] + y["joint_not_add"]
            and y["neither"] == y["joint_only"] + y["add_not_joint"] + y["both_miss"]
            and y["changed"] == y["joint_extra"] + y["add_extra"]
            and y["arms"]["both"]["after"] - y["arms"]["add"]["after"]
            == y["joint_extra"] - y["add_extra"]
            and all(sum(v["paths"]) == 384 for v in y["arms"].values()),
            "threshold partition",
        )
    return out


def replication(rows):
    check(len(rows) == len(p.PANELS), "panel count")
    keys = rows[0]
    return {
        metric: {
            key: {s: all(row[key][metric][s] for row in rows) for s in ("pos", "neg")}
            for key in keys
        }
        for metric in ("win", "margin")
    }


def cross(rows):
    return {
        m: [
            role
            for role in p.BRANCHES
            if v["insert." + role]["neg"] and v["restore." + role]["pos"]
        ]
        for m, v in rows.items()
    }


def main(root=p.ROOT):
    jobs, meta = e.d.load(root)
    geometry, frames = {}, {}
    matched, measures, blocks = defaultdict(list), defaultdict(list), defaultdict(list)
    for i in range(24):
        panel = p.PANELS[i // 8]
        prompt, answer, cue = p.FRAMES[i % 8]
        for dose in p.DOSES:
            key = f"{panel}.{prompt}.{answer}.{cue}.{dose}"
            ctx = e.d.context(jobs, i, dose)
            geometry[key] = ctx[-1]
            data = {}
            for letter in "AC":
                tag = f"{panel}.{dose}.{letter}.{cue}"
                result, values, cells = e.frame(jobs, i, dose, letter, ctx)
                frames[key + "." + letter] = result
                blocks[tag].append(result)
                measures[tag].append(values)
                data[letter] = cells
            if cue == "last":
                matched[panel + "." + dose].append(e.match(data))
    count = e.pine.oak.tally(frames)
    check(count == 13824 <= p.FAMILY and len(frames) == 96, "sign inventory")
    passed = {
        k: e.old.combine([v["comparisons"] for v in rows]) for k, rows in blocks.items()
    }
    repeated = {}
    for tag in passed:
        panel, short = tag.split(".", 1)
        if panel == p.PANELS[0]:
            repeated[short] = replication([passed[x + "." + short] for x in p.PANELS])
    return {
        **meta,
        "count": count,
        "frames": frames,
        "geometry": geometry,
        "behavior": {k: summarize(rows) for k, rows in blocks.items()},
        "intervals": {
            k: e.old.intervals(rows, seed=p.SEED) for k, rows in measures.items()
        },
        "matched": dict(matched),
        "passed": passed,
        "repeated": repeated,
        "recurrent": {k: cross(rows) for k, rows in repeated.items()},
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
