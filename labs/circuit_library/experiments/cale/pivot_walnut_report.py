"""Compare matched reversals, paired differences, readout changes and row ablations."""

import json
from collections import defaultdict

import numpy as np

from experiments.cale import pivot_walnut as p
from experiments.cale import pivot_walnut_data as data
from experiments.cale.causal_stats import check
from experiments.cale.pivot_peach_report import draws
from experiments.cale.pivot_pecan_report import adherence
from experiments.cale.pivot_quince_report import contrasts

ENDPOINTS = (*p.CORNERS, "follow")
NAMES = (
    *(k + "." + c for k in (*p.EDGES, *p.INTERACTIONS) for c in ENDPOINTS),
    *data.MIX_EDGES,
    *("erase." + k for k in p.READER),
    *("delta." + k for k in p.MIXED),
)


def cube(row, last):
    states = {}
    for k in data.LABELS:
        arms = {c: row[k + "." + c] for c in p.CORNERS}
        score = np.zeros((96, 4, 5))
        for j, v in enumerate(arms.values()):
            score[:, j, :4] = v[:, :4]
        score[:, 3, 4] = adherence(row["host"], arms, last)
        states[k] = score
    return states


def changes(row, last):
    states = cube(row, last)
    direct = {}
    for k, (a, b, _) in p.EDGES.items():
        direct[k] = np.stack(
            [states[v] - states[a] for v in (b, k + ".plus", k + ".minus")], 2
        )
    for k, (x, y) in p.INTERACTIONS.items():
        direct[k] = direct[x] - direct[y]

    def vectors(keys, base):
        z = np.stack([row[k][:, :5] - base[:, :5] for k in keys], 1)
        z[:, :, 4] = 0
        return z

    extra = [
        vectors((b, k + ".plus", k + ".minus"), row[a])
        for k, (a, b) in data.MIX_EDGES.items()
    ]
    erase = {}
    for k in p.READER:
        base = row["host" if k == "host" else k + ".skip"]
        erase[k] = vectors([f"reader.{v}.{k}" for v in p.VARIANTS], base)
    extra.extend(erase.values())
    extra.extend(erase[k] - erase["host"] for k in p.MIXED)
    y = np.concatenate([*direct.values(), np.stack(extra, 1)], 1)
    check(y.shape == (96, len(NAMES), 3, 5), "one paired observation per stem")
    return y


def allowed(baseline, geometry, reader):
    ok = {k: g["matched"] for k, g in geometry.items()}
    ok.update({k: ok[a] and ok[b] for k, (a, b) in p.INTERACTIONS.items()})
    mask = []
    for name in NAMES:
        if name.startswith(("erase.", "delta.")):
            valid = reader
        elif name in data.MIX_EDGES:
            valid = ok[name]
        else:
            valid = ok[name.rsplit(".", 1)[0]]
        mask.append(bool(valid and baseline))
    return np.array(mask)


def partition(v):
    # Compare every item, never condition the significance tests on a change.
    value, scale, gate, full = (z.astype(bool) for z in v)
    change = value != full
    s = scale == full
    g = gate == full
    out = {
        k: int((change & mask).sum())
        for k, mask in {
            "scale": s & ~g,
            "gate": g & ~s,
            "either": s & g,
            "both": ~s & ~g,
        }.items()
    }
    check(sum(out.values()) == int(change.sum()), "disjoint decision partitions")
    return {
        **out,
        "different": int(change.sum()),
        "gain": int((change & full).sum()),
        "loss": int((change & value).sum()),
        "same_peer": int((value & full).sum()),
        "offset": int(((~change) & (~s | ~g)).sum()),
    }


def describe(rows, deltas, last):
    check(len(rows) == len(deltas) == 8, "four wordings and two recipient ends")
    # Preserve the two sides of every original pair at even and odd offsets.
    outcomes = {}
    scores = {}
    names = [
        "host",
        *(k + "." + c for k in p.LABELS for c in p.CORNERS),
        *(f"{k}.m{m}" for k in p.MIXED for m in p.MIX),
        *(f"reader.{v}.{k}" for k in p.READER for v in p.VARIANTS),
    ]
    stacked = {k: np.stack([r[k] for r in rows], axis=1).reshape(-1, 7) for k in names}
    host = stacked["host"]
    for k, y in stacked.items():
        scores[k] = {
            "strict": int(y[:, 0].sum()),
            "peer": int(y[:, 2].sum()),
            "margin": float(y[:, 1].mean()),
            "gap": float(y[:, 3].mean()),
            "top": int(y[:, 4].sum()),
            "ties": int(y[:, 5].sum()),
            "flips": int((y[:, 6] != host[:, 6]).sum()),
            "transfers": int((host[:, 0] * y[:, 2]).sum()),
        }
    for k in p.LABELS:
        z = adherence(host, {c: stacked[k + "." + c] for c in p.CORNERS}, last).reshape(
            96, 4, 2
        )
        outcomes[k] = {
            "count": int(z.sum()),
            "ends": z.sum((0, 1)).astype(int).tolist(),
            "stems": int(z.all((1, 2)).sum()),
        }
    reader = {}
    for k in p.READER:
        original = stacked["host" if k == "host" else k + ".skip"]
        reader[k] = [
            int((original[:, 6] != stacked[f"reader.{v}.{k}"][:, 6]).sum())
            for v in p.VARIANTS
        ]
    disagreement = {
        k: partition([stacked[f"{k}.m{m}"][:, 2] for m in p.MIX]) for k in p.MIXED
    }
    counts = {}
    for key, (a, b, _) in p.EDGES.items():
        after = [b, key + ".plus", key + ".minus"]
        counts[key] = {"follow": [], "peer": []}
        for arm in after:
            group = {
                c: np.concatenate([r[arm + "." + c] for r in rows]) for c in p.CORNERS
            }
            counts[key]["follow"].append(
                int(
                    adherence(
                        np.concatenate([r["host"] for r in rows]), group, last
                    ).sum()
                )
            )
            counts[key]["peer"].append(int(group["skip"][:, 2].sum()))
    means = np.mean(deltas, axis=0)
    per_stem = means[:, :, 0, :].reshape(96, -1)
    intervals = []
    for start in range(0, per_stem.shape[1], 100):
        samples = draws(p.SEED) @ per_stem[:, start : start + 100] / 96
        intervals.append(np.quantile(samples, [0.025, 0.975], axis=0))
    return {
        "n": len(host),
        "scores": scores,
        "patterns": outcomes,
        "reader_flips": reader,
        "disagreement": disagreement,
        "destinations": counts,
        "mean": means.mean(0).tolist(),
        "intervals": np.hstack(intervals).reshape(2, -1, 5).tolist(),
    }


def main(root=p.ROOT):
    jobs, meta = data.load(root)
    checks, frames, panels = {}, {}, {}
    tally = defaultdict(list)
    tails = 0
    check(len(NAMES) == len(set(NAMES)), "unique names")
    for g, label in enumerate(p.PANELS):
        for j, cue in enumerate(("first", "last")):
            rows, deltas = [], []
            for f in range(4):
                i = g * 8 + 2 * f + j
                check(p.FRAMES[i % 8][2] == cue, "cue order")
                baseline, geometry, sides = data.frame(jobs, i)
                reader = data.old.parameter(meta["readers"][label[:2]])
                gates = allowed(baseline["eligible"], geometry, reader)
                checks[i] = {
                    "baseline": baseline,
                    "geometry": geometry,
                    "reader": reader,
                }
                for c, row in zip(label[:2], sides, strict=True):
                    diff = changes(row, bool(j))
                    stats = contrasts(diff, np.ones(96, bool), True)
                    for item in stats:
                        item["pass"] = (
                            np.array(item["pass"]) & gates[:, None]
                        ).tolist()
                    frames[f"{i}.{c}"] = stats
                    tally[c + "." + cue].append([a["pass"] for a in stats])
                    tails += len(NAMES) * 2 * 3 * 5
                    rows.append(row)
                    deltas.append(diff)
            panels[label + "." + cue] = describe(rows, deltas, bool(j))
    check(
        len(tally) == len(panels) == 8
        and all(len(v) == 8 for v in tally.values())
        and tails == p.TAILS <= p.FAMILY,
        "fixed family",
    )
    return {
        **meta,
        "effects": NAMES,
        "tails": tails,
        "panels": panels,
        "checks": checks,
        "frames": frames,
        "votes": {k: np.sum(v, axis=0).tolist() for k, v in tally.items()},
    }


if __name__ == "__main__":
    print(json.dumps(main(), separators=(",", ":"), allow_nan=False))
