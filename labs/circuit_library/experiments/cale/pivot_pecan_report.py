"""Paired tests of residual, readout and reader changes on native decisions."""

import json
from collections import defaultdict

import numpy as np

from experiments.cale import pivot_pecan as p
from experiments.cale import pivot_pecan_data as data
from experiments.cale.causal_stats import check
from experiments.cale.pivot_peach_report import draws
from experiments.cale.pivot_quince_report import contrasts


def effects(path):
    direct = (*p.CORNERS, "corners")
    if path not in p.MIXED:
        return direct
    return (
        *direct,
        *data.MIX,
        "m7",
        *("erase_" + k for k in p.STATES),
        *("diff_" + k for k in p.STATES[1:]),
    )


def adherence(host, values, last):
    # Strict full-vocabulary wins in all four configurations on the SAME input.
    dest = 2 if last else 0
    return (
        host[:, 0]
        * values["write"][:, 0]
        * values["skip"][:, dest]
        * values["joint"][:, dest]
    )


def changes(side, path, last):
    row = side[path]
    host = row["host"]
    # The cut starts at full, even though residual and MLP are separated as usual.
    start = {
        k: side["full"]["actual." + k] if path == "cut" else host for k in p.CORNERS
    }
    base_follow = adherence(host, start, last)
    outputs = []
    for v in p.VARIANTS:

        def col(k, v=v):
            return row[v + "." + k]

        after = {k: col(k) for k in p.CORNERS}
        result = {k: after[k] - start[k] for k in p.CORNERS}
        # Column five is reserved for the conjunction. Single-vertex tests
        # use the four scalar outcomes only. Unused outcomes have p=1.
        result["corners"] = np.zeros_like(host)
        if path in p.MIXED:
            for k in data.MIX:
                result[k] = col(k) - host
            result["m7"] = result["skip"]
            for k in p.STATES:
                before = host if k == "host" else row["actual." + k]
                result["erase_" + k] = row[f"reader.{v}.{k}"] - before
            for k in p.STATES[1:]:
                result["diff_" + k] = result["erase_" + k] - result["erase_host"]
        check(tuple(result) == effects(path), "contrast order")
        out = np.stack(list(result.values()), 1)[:, :, :5]
        out[:, :, 4] = 0
        out[:, 3, 4] = adherence(host, after, last) - base_follow
        outputs.append(out)
    return np.stack(outputs, 2)


def summarize(rows, path, last, deltas):
    # Each of 96 stems keeps the two endings and the four wordings together.
    check(len(rows) == 8 and len(deltas) == 8, "paired wording inventory")
    values = {
        key: np.stack([r[key] for r in rows], axis=1).reshape(-1, 7)
        for key in sorted(rows[0])
    }
    host = values["host"]
    records = {}
    for key, a in values.items():
        records[key] = {
            "correct": int(a[:, 4].sum()),
            "strict": int(a[:, 0].sum()),
            "margin": float(a[:, 1].mean()),
            "peer": int(a[:, 2].sum()),
            "gap": float(a[:, 3].mean()),
            "ties": int(a[:, 5].sum()),
            "flips": int((a[:, 6] != host[:, 6]).sum()),
            "to_peer": int((host[:, 0] * a[:, 2]).sum()),
        }
    follow, stems = {}, {}
    for v in p.VARIANTS:
        ok = adherence(host, {k: values[v + "." + k] for k in p.CORNERS}, last)
        follow[v] = int(ok.sum())
        # Descriptive only. Every wording in both directions on the same stem.
        stems[v] = int(ok.reshape(96, 8).all(1).sum())
    reader = {}
    if path in p.MIXED:
        for k in p.STATES:
            old = host if k == "host" else values["actual." + k]
            reader[k] = [
                int((old[:, 6] != values[f"reader.{v}.{k}"][:, 6]).sum())
                for v in p.VARIANTS
            ]
    actual = np.stack(deltas, 1).mean(1)[:, :, 0, :]
    draws_mean = draws(p.SEED) @ actual.reshape(96, -1) / 96
    intervals = np.quantile(draws_mean, [0.025, 0.975], axis=0).reshape(
        2, len(effects(path)), 5
    )
    return {
        "n": len(host),
        "scores": records,
        "follow": follow,
        "complete_stems": stems,
        "reader_flips": reader,
        "mean": np.mean(deltas, axis=(0, 1)).tolist(),
        "intervals": intervals.tolist(),
    }


def main(root=p.ROOT):
    jobs, meta = data.load(root)
    checks, frames, panels = {}, {}, {}
    counts = defaultdict(list)
    groups = defaultdict(list)
    tails = 0
    for i in range(32):
        label = p.PANELS[i // 8]
        cue = p.FRAMES[i % 8][2]
        last = cue == "last"
        baseline, geometry, sides = data.frame(jobs, i)
        param = data.parameter(meta["readers"][label[:2]])
        checks[i] = {"baseline": baseline, "geometry": geometry, "parameter": param}
        for path in p.PATHS:
            for c, side in zip(label[:2], sides, strict=True):
                delta = changes(side, path, last)
                allowed = baseline["eligible"] and geometry[path]["matched"]
                stats = contrasts(delta, np.ones(96, bool), allowed)
                if path in p.MIXED and not param:
                    for item in stats:
                        item["pass"][-7:] = [[False] * 5 for _ in range(7)]
                key = f"{c}.{cue}.{path}"
                frames[f"{i}.{key}"] = {"eligible": allowed, "stats": stats}
                counts[key].append([s["pass"] for s in stats])
                groups[label, cue, path].append((side[path], delta))
                tails += 2 * delta.shape[1] * delta.shape[2] * delta.shape[3]
    votes = {}
    for k, z in counts.items():
        check(len(z) == 8, "two panels, four wordings")
        votes[k] = np.sum(z, 0).tolist()
    for (panel, cue, path), series in groups.items():
        rows, deltas = zip(*series, strict=True)
        panels[f"{panel}.{cue}.{path}"] = summarize(rows, path, cue == "last", deltas)
    check(len(panels) == len(votes) == 64 and tails == p.TAILS <= p.FAMILY, "family")
    return {
        **meta,
        "effects": {k: effects(k) for k in p.PATHS},
        "tails": tails,
        "checks": checks,
        "frames": frames,
        "votes": votes,
        "panels": panels,
    }


if __name__ == "__main__":
    print(json.dumps(main(), separators=(",", ":"), allow_nan=False))
