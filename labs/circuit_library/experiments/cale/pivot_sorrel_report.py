"""Read full-vocabulary outcomes, direct paths and both counterfactual directions."""

import json

import numpy as np

from experiments.cale import pivot_sorrel as p
from experiments.cale import pivot_sorrel_data as data
from experiments.cale.causal_stats import check
from experiments.cale.pivot_peach_report import draws
from experiments.cale.pivot_quince_report import contrasts


def changes(t, h):
    deltas = {}
    for k in data.edges(h):
        base = t[k + ".start" if k in data.BASIC else "fixed3.start"]
        deltas[k] = np.stack(
            [t[k + "." + v][:, :4] - base[:, :4] for v in p.VARIANTS], 1
        )
    for a in p.AXES:
        for k in p.STATES:
            edit = np.stack(
                [t[f"{a}.{v}.{k}"][:, :4] - t[k][:, :4] for v in p.VARIANTS], 1
            )
            deltas[a + "." + k] = edit
            if k != "host":
                deltas[a + ".net" + k] = edit - deltas[a + ".host"]
    names = data.edges(h) + data.PARAM
    check(set(deltas) == set(names), "complete changes")
    return np.stack([deltas[k] for k in names], axis=1)


def describe(x, host):
    ids, counts = np.unique(x[:, 6].astype(int), return_counts=True)
    return {
        "strict": int(x[:, 0].sum()),
        "margin": float(x[:, 1].mean()),
        "peer": int(x[:, 2].sum()),
        "gap": float(x[:, 3].mean()),
        "correct": int(x[:, 4].sum()),
        "ties": int(x[:, 5].sum()),
        "flips": int((x[:, 6] != host[:, 6]).sum()),
        "winners": {str(k): int(n) for k, n in zip(ids, counts, strict=True)},
    }


def summarize(row, h, gates, weights):
    changeset = changes(row, h)
    votes = contrasts(changeset, np.ones(96, bool), True)
    for item in votes:
        item["pass"] = (np.asarray(item["pass"]) & np.asarray(gates)[:, None]).tolist()
    # Use identical random counts for the two ends and every wording of a stem.
    actual = changeset[:, :, 0]
    chunks = []
    for portion in np.array_split(actual, 8, axis=1):
        z = weights @ portion.reshape(96, -1) / 96
        chunks.append(np.quantile(z, [0.025, 0.975], axis=0))
    intervals = np.hstack(chunks).reshape(2, -1, 4)
    return {
        "outcomes": {
            k: describe(x, row["host"])
            for k, x in row.items()
            if not k.endswith((".plus", ".minus"))
        },
        "mean": changeset.mean(0).tolist(),
        "intervals": intervals.tolist(),
        "votes": votes,
    }


def replicated(frames, c, cue, h, d, k):
    """Require opposite signs in reverse and both panels. No unpaired pooling."""
    out = []
    for start in (h, h ^ d):
        names = data.edges(start) + data.PARAM
        index = names.index(k)
        offset = 16 if c in "BD" else 0
        for panel in range(2):
            i = offset + panel * 8 + 2 * start + cue
            votes = frames[f"{i}.{c}"]["votes"]
            sign = np.array(votes[0]["pass"][index], int) - np.array(
                votes[1]["pass"][index], int
            )
            out.append(sign if h == start else -sign)
    return np.where(np.all(np.asarray(out) == out[0], axis=0), out[0], 0).tolist()


def onset(steps, direction=1):
    passed = [i for i, step in enumerate(steps) if step == direction]
    sustained = next(
        (i for i in passed if len(steps) - i == len(passed) - passed.index(i)), None
    )
    return [
        p.STEPS[i] if i is not None else None
        for i in (passed[0] if passed else None, sustained)
    ]


def reduce_frames(frames):
    output = {}
    for c in "ABCD":
        for j, cue in enumerate(("first", "last")):
            result = {}
            for h in range(4):
                for d in p.CHANGES:
                    if h < (h ^ d):
                        result[f"{h}{h ^ d}"] = {
                            k: replicated(frames, c, j, h, d, k + str(d))
                            for k in p.ROLES
                        }
            for mode in p.DEPTH:
                result[mode] = [
                    replicated(frames, c, j, 0, 3, mode + "." + k) for k in p.STEPS
                ]
            result["gap_onset"] = {k: onset([z[3] for z in result[k]]) for k in p.DEPTH}
            output[c + "." + cue] = result
    return output


def main(root=p.ROOT):
    jobs, meta = data.load(root)
    weights = draws(p.SEED)
    checks, frames, readers = {}, {}, {}
    for pair, params in meta["readers"].items():
        readers[pair] = {}
        for axis, edit in params.items():
            movements = []
            for job in jobs:
                start = 0 if pair == "AC" else 16
                for row in job[start : start + 16]:
                    z = row["routes"]["cross"]["scores"]
                    movements.extend(
                        int(a[5] != b[5])
                        for a, b in zip(
                            z["host"], z[axis + ".actual.host"], strict=True
                        )
                    )
            readers[pair][axis] = {
                "flips": sum(movements),
                "total": len(movements),
                "matched": data.old.parameter(edit),
                "drift": abs(edit["other_before"] - edit["other_after"]),
                "removed": abs(edit["before"] - edit["after"]),
            }
    tails = 0
    for i in range(32):
        h = i % 8 // 2
        pair = p.PANELS[i // 8][:2]
        baseline, geometry, sides = data.frame(jobs, i)
        names = data.edges(h) + data.PARAM
        gates = [geometry[k]["matched"] for k in data.edges(h)]
        gates.extend(readers[pair][k.split(".")[0]]["matched"] for k in data.PARAM)
        allowed = [gate and baseline["eligible"] for gate in gates]
        checks[i] = {
            "baseline": baseline,
            "geometry": geometry,
            "effects": names,
            "allowed": allowed,
        }
        for c, row in zip(pair, sides, strict=True):
            frames[f"{i}.{c}"] = summarize(row, h, allowed, weights)
            tails += len(names) * 24
    check(len(frames) == 64 and tails == p.TAILS <= p.FAMILY, "fixed family")
    return {
        **meta,
        "parameters": readers,
        "checks": checks,
        "frames": frames,
        "tails": tails,
        "votes": reduce_frames(frames),
    }


if __name__ == "__main__":
    print(json.dumps(main(), separators=(",", ":"), allow_nan=False))
