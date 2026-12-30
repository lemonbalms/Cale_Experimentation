"""Test independent endings and inspect full native decisions with tied scores."""

import json
from collections import defaultdict

import numpy as np

from experiments.cale import pivot_quince as p
from experiments.cale import pivot_quince_data as data
from experiments.cale.causal_stats import check
from experiments.cale.pivot_alder_factor import tail
from experiments.cale.pivot_peach_report import draws


def masks(host):
    near = abs(host[:, 1]) <= p.LIMIT
    return {"all": np.ones(len(host), bool), "near": near, "far": ~near}


def pairs(case):
    z = {k: np.stack([case[t + "." + k] for t in p.VARIANTS], 1) for k in p.STATES}
    z["source"] = np.broadcast_to(case["source"][:, None], z["full"].shape)
    return [(z[a], z[b]) for a, b in p.EFFECTS.values()]


def contrasts(changes, keep, eligible):
    # 96 stems x 16 effects x 3 variants x 5 metrics. Each selected
    # stem retains its original block, including when a band is empty.
    actual = changes[:, :, 0]
    controls = np.abs(changes[:, :, 1:])
    ref = np.concatenate([np.zeros_like(controls[:, :, :1]), controls], axis=2)
    stats = []
    for sign in (1, -1):
        x = sign * actual[:, :, None] - ref
        votes = np.sign(x) * keep[:, None, None, None]
        pos = (votes > 0).sum(0)
        neg = (votes < 0).sum(0)
        weak = votes.reshape(4, 24, *votes.shape[1:]).sum(1).min(0)
        probs = np.array(
            [tail(int(y), int(n)) for y, n in zip(pos.flat, neg.flat, strict=True)]
        ).reshape(pos.shape)
        accept = (weak > 0) & (probs < 0.025 / p.FAMILY)
        ok = accept.all(1) & bool(eligible and keep.sum() >= 24)
        stats.append(
            {
                "yes": pos.tolist(),
                "no": neg.tolist(),
                "weak": weak.astype(int).tolist(),
                "p": probs.tolist(),
                "pass": ok.tolist(),
            }
        )
    return stats


def describe(series, band):
    # Keep all four wordings and both endings together in each resampled stem.
    check(len(series) == 8, "two endings by four wordings")
    selection = np.stack([masks(c["host"])[band] for c in series], 1)
    n = int(selection.sum())
    out = {"n": n, "stems": int(selection.any(1).sum())}
    if not n:
        return out
    w = draws(p.SEED)
    den = w @ selection.sum(1).astype(float)
    out["draws"] = int((den > 0).sum())
    batch = np.stack([np.stack([a, b], 0) for c in series for a, b in pairs(c)], 0)
    # 8 endings/wordings x 16 effects x 2 endpoints x 96 x 3 variants x 6 fields.
    top, bottom = batch.reshape(8, len(p.EFFECTS), 2, 96, 3, 6).transpose(
        2, 3, 0, 1, 4, 5
    )
    a, b = top[selection], bottom[selection]
    delta = a - b
    flip = a[..., 5] != b[..., 5]
    gains = delta[..., 2] > 0
    losses = delta[..., 2] < 0
    strict_change = delta[..., 3]
    for name, v in zip(("after", "before"), (a, b), strict=True):
        out[name] = {
            "correct": v[:, :, 0, 2].sum(0).astype(int).tolist(),
            "strict": v[:, :, 0, 3].sum(0).astype(int).tolist(),
            "ties": (v[:, :, 0, 1] == 0).sum(0).tolist(),
            "margin": v[:, :, 0, 1].mean(0).tolist(),
        }
    out.update(
        flips=flip.sum(0).tolist(),
        gains=gains.sum(0).tolist(),
        losses=losses.sum(0).tolist(),
        strict_gain=(strict_change > 0).sum(0).tolist(),
        strict_loss=(strict_change < 0).sum(0).tolist(),
        mean=delta[..., :5].mean(0).tolist(),
    )
    # Percentile intervals on the actual margin and change in top-1 accuracy.
    per_stem = (((top - bottom)[:, :, :, 0, 1:3]) * selection[:, :, None, None]).sum(1)
    samples = (w @ per_stem.reshape(96, -1))[den > 0] / den[den > 0, None]
    out["intervals"] = (
        np.quantile(samples, [0.025, 0.975], axis=0).reshape(2, -1, 2).tolist()
    )
    return out


def main(root=p.ROOT):
    jobs, meta = data.load(root)
    checks, tests, groups, cells = {}, {}, defaultdict(list), defaultdict(list)
    tails = 0
    for i in range(32):
        baseline, frame = data.frame(jobs, i)
        label = p.PANELS[i // 8]
        cue = p.FRAMES[i % 8][2]
        checks[i] = {
            "baseline": baseline,
            "geometry": {k: z[0] for k, z in frame.items()},
        }
        for path, (geo, sides) in frame.items():
            eligible = baseline["eligible"] and geo["matched"]
            groups[f"{label}.{cue}.{path}"].extend(sides)
            for c, case in zip(label[:2], sides, strict=True):
                change = np.stack([(a - b)[..., :5] for a, b in pairs(case)], 1)
                for band, keep in masks(case["host"]).items():
                    result = contrasts(change, keep, eligible)
                    tag = f"{c}.{cue}.{path}.{band}"
                    tests[f"{i}.{tag}"] = {
                        "n": int(keep.sum()),
                        "eligible": eligible,
                        "stats": result,
                    }
                    cells[tag].append([s["pass"] for s in result])
                    tails += 2 * change.shape[1] * change.shape[2] * change.shape[3]
    votes = {}
    for key, items in cells.items():
        check(len(items) == 8, "replication cells")
        votes[key] = np.array(items).sum(0).tolist()
    panels = {
        f"{tag}.{band}": describe(group, band)
        for tag, group in groups.items()
        for band in p.BANDS
    }
    check(
        tails == p.TAILS <= p.FAMILY and len(panels) == len(votes) == 120,
        "tested family",
    )
    return {
        **meta,
        "tails": tails,
        "checks": checks,
        "frames": tests,
        "votes": votes,
        "panels": panels,
    }


if __name__ == "__main__":
    print(json.dumps(main(), separators=(",", ":"), allow_nan=False))
