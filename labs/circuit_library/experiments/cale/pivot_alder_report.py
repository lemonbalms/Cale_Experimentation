"""Report transition evidence on 960 stems and the five-factor map on 96."""

import json
from unittest.mock import patch

import numpy as np

from experiments.cale import pivot_alder as p
from experiments.cale import pivot_alder_data as d
from experiments.cale import pivot_alder_factor as factor
from experiments.cale import pivot_oak_report as oak
from experiments.cale.causal_stats import check
from experiments.cale.pivot_oak_data import win


def intervals(trials):
    """Descriptive percentile intervals, resampling entire stems across wordings."""
    result = {}
    for n in (96, 960):
        rng = np.random.Generator(np.random.PCG64(4572026))
        cols = {}
        for name, series in trials.items():
            for metric, items in series.items():
                if len(items[0]) == n:
                    z = np.stack(items, axis=1)
                    check(z.shape == (n, 4), "stem-level bootstrap")
                    cols[name, metric] = z.mean(axis=1)
        data = np.stack(list(cols.values()), axis=1)
        means = data.mean(axis=0)
        prob = np.full(n, 1 / n)
        blocks = []
        for _ in range(100):
            counts = rng.multinomial(n, prob, size=100)
            blocks.append((counts @ data) / n)
        low, high = np.quantile(np.concatenate(blocks), [0.025, 0.975], axis=0)
        for j, (name, key) in enumerate(cols):
            result.setdefault(name, {})[key] = list(
                map(float, (means[j], low[j], high[j]))
            )
    return result


def collect_evidence(root):
    meta = []
    batches = {k: [[] for _ in p.FRAMES] for k in p.old.GROUPS}
    tokens = set(json.loads((root / "pivot-oak.json").read_bytes())["tokens"])
    for b in range(4):
        jobs, info = d.load(root, b)
        meta.append(info)
        check(tokens.isdisjoint(info["tokens"]), "distinct batches")
        tokens.update(info["tokens"])
        for i in range(24):
            key = p.old.GROUPS[i // 8] if not b else "AC"
            batches[key][i % 8].append(d.align(jobs, b, i))
        del jobs
    check(
        len(tokens) == 15 and all(m["geometry"] == meta[0]["geometry"] for m in meta),
        "shared basis",
    )
    return batches, meta


def solve(batches, matched):
    frames, paths, trials = {}, {}, {}
    for group, rows in batches.items():
        for i in range(1, 8, 2):
            tag = ".".join((group, *p.FRAMES[i][:2]))
            parts = [rows[n] for n in (i, i - 1)]
            pair = [d.pooled(chunk) for chunk in parts]
            check(
                all(len(f["ok"]) == (960 if group == "AC" else 96) for f in pair),
                "correct denominator",
            )
            with patch.object(oak, "Family", factor.Family):
                frames[tag] = oak.frame(pair, matched)
            oak.collect(trials, group, pair[0])
            for k in p.SWAPS:
                last = pair[0]
                _, back, rescued = oak.recover(last, k)
                counts = trials[
                    group + "." + p.old.PANELS[p.old.GROUPS.index(group)][1] + "." + k
                ]
                for key, vals in {
                    "pair_only": back["pair"] & ~back["other"],
                    "recovered": back["live"],
                    "retained": back["live"] & rescued("live", "protected"),
                    "flip": last["ok"]
                    * (
                        (
                            win(last["data"][k]["live"]["original"]) == last["truth"]
                        ).astype(int)
                        - (win(last["data"][k]["live"]["protected"]) == last["truth"])
                    ),
                }.items():
                    counts.setdefault(key, []).append(vals[:, 1])
            focus = [chunk[0] for chunk in parts]
            preserved, _ = oak.preservation(focus)
            paths[tag] = {}
            for k in p.SWAPS:
                valid = (
                    matched
                    and preserved
                    and all(
                        f["eligibility"]["eligible"]
                        and f["input"][k]["group"]["matched"]
                        for f in focus
                    )
                )
                paths[tag][k] = {}
                for pos, f in zip(("last", "first"), focus, strict=True):
                    paths[tag][k][pos] = factor.evaluate(f, k, valid)
    return frames, paths, intervals(trials)


def decision(frames):
    decisions = {}
    for k in p.SWAPS:
        rows = [
            f["contrasts"][k][1] for name, f in frames.items() if name.startswith("AC.")
        ]
        check(len(rows) == 4, "four wordings")
        gates = {q: all(x["verdict"][q] for x in rows) for q in rows[0]["verdict"]}
        stats = {q: [v["tests"][q + ".more"]["pass"] for v in rows] for q in p.TESTS}
        decisions[k] = {
            "tests": stats,
            "gates": gates,
            "confirmed": all(all(t) for t in stats.values())
            and all(
                gates[q] for q in ("stream_pair", "recovery", "live", "loss", "raw")
            ),
        }
    return decisions


def main(root=p.ROOT):
    batches, meta = collect_evidence(root)
    frames, paths, ci = solve(batches, meta[0]["geometry"]["matched"])
    count = oak.tally(frames) + oak.tally(paths)
    check(count == 16128 <= p.FAMILY and oak.tally(frames) == 5088, "registered tests")
    return {
        "version": 457,
        "count": count,
        "meta": meta,
        "decisions": decision(frames),
        "frames": frames,
        "paths": paths,
        "intervals": ci,
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
