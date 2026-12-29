"""Independently score early and final letter reads with explicit tie handling."""

import json
from pathlib import Path

import numpy as np

from experiments.cale import binding_plan as p
from experiments.cale import binding_seal as seal
from experiments.cale import causal_glyph_report as common
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

DIMS = (48, 2, 16)
LENSES = ("attn", "mlp")
DOMAINS = ("standard", "permuted", "all")


def cells(scope):
    check(scope in DOMAINS, "unknown domain")
    return np.array(
        [k for k in range(16) if scope == "all" or bool(k & 2) == (scope == "permuted")]
    )


def native(folder):
    seed = seal.verify(folder)
    rows = p.generate(seed)
    by_id = {r["id"]: i for i, r in enumerate(rows)}
    seen = set()
    x = np.full((80, len(rows), 4), np.nan)
    hashes = []
    for j in range(3):
        data = preflight.read(folder / f"part-{j}.json")
        check(
            data["conditions"] == seal.SIGNED[seed]
            and data["order"] == "layer,batch,post_attn_or_post_mlp,row,ABCD",
            "order",
        )
        indices = np.array([[by_id[n] for n in batch] for batch in data["ids"]])
        check(indices.shape == (64, 8) and np.all(indices // 32 % 3 == j), "shard")
        check(
            set(data["states"]) == {f"{tag}{i}" for tag in "RAXH" for i in range(64)}
            and all(len(s) == 64 for s in data["states"].values()),
            "snapshots",
        )
        v = np.array(data["logits"])
        check(v.shape == (40, 64, 2, 8, 4), "logit shape")
        x[:, indices] = v.transpose(0, 2, 1, 3, 4).reshape(80, 64, 8, 4)
        seen.update(indices.flatten().tolist())
        hashes.append(lab_plan.digest(data))
    check(len(seen) == len(rows) and np.isfinite(x).all(), "native coverage")
    return rows, x.reshape(80, *DIMS, 4), hashes


def keys(rows):
    target = np.array([p.axes(r)["label"] for r in rows]).reshape(DIMS)
    rival = target[..., np.arange(16) ^ 1]
    truth = np.array([r["gold"] for r in rows]).reshape(DIMS)
    check(
        (rival != target).all()
        and np.array_equal(
            truth == target, np.broadcast_to(np.arange(16) % 2, DIMS).astype(bool)
        ),
        "target",
    )
    return target, rival, truth


def features(v, y):
    target, rival, truth = y
    winner = common.winner(v)
    a, b = [
        np.take_along_axis(v, k[..., None], axis=-1)[..., 0] for k in (target, rival)
    ]
    ordered = np.sort(v, axis=-1)
    return {
        "score": a - b,
        "choice": (winner == target) * 1.0 - (winner == rival) * 1.0,
        "tracked": winner == target,
        "truth": winner == truth,
        "ties": winner == 4,
        "gap": ordered[..., -1] - ordered[..., -2],
    }


def bounds(x):
    check(x.shape[:3] == DIMS, "list unit")
    flat = x.reshape(48, -1)
    panels = np.stack([v.mean(0) for v in np.split(flat, 2)])
    means = flat.mean(0)
    low, high = np.quantile(
        common.weights() @ flat, [0.025 / 512, 1 - 0.025 / 512], axis=0
    )

    def reform(v):
        return v.round(10).reshape(x.shape[1:])

    return {
        k: reform(v)
        for k, v in (
            ("low", low),
            ("high", high),
            ("mean", means),
            ("small_panel", panels.min(0)),
        )
    }


def pairs(tracked, scope):
    group = cells(scope)
    out = {}
    for key, k in p.MASKS.items():
        if scope != "all" and k & 2:
            continue
        first = group[group < (group ^ k)]
        out[key] = (tracked[..., first] & tracked[..., first ^ k]).sum(0)
    return out


def grade_native(f, detail=False):
    result = {}
    bounds_cache = {}
    for d in DOMAINS:
        ix = cells(d)
        counts = f["tracked"].sum(0)[:, ix]
        matched = pairs(f["tracked"], d)
        # Full-layout eligibility uses exactly the four registered paired tests.
        if d == "all":
            matched = {k: matched[k] for k in ("label", "slot", "standard", "particle")}
        eligible = bool(
            counts.min() >= 36 and all(a.min() >= 32 for a in matched.values())
        )
        sufficient = eligible
        if eligible or detail:
            for metric in ("score", "choice"):
                if metric not in bounds_cache:
                    bounds_cache[metric] = bounds(f[metric])
                sufficient &= all(
                    bool((bounds_cache[metric][k][:, ix] > 0).all())
                    for k in ("small_panel", "low")
                )
        obs = {
            "min_tracked": int(counts.min()),
            "min_pair": {k: int(z.min()) for k, z in matched.items()},
            "pass": sufficient,
        }
        for key in ("truth", "ties", "tracked"):
            v = f[key][..., ix].reshape(48, 2, -1, 2)
            obs[key] = v.sum((0, 1, 2)).tolist()
        obs["gap"] = float(f["gap"][..., ix].mean())
        obs["tracked_minus_rival"] = float(f["score"][..., ix].mean())
        result[d] = obs
    if detail:
        result["cells"] = {
            k: (a.sum(0) if a.dtype == bool else a.mean(0)).tolist()
            for k, a in f.items()
        }
        result["bounds"] = {
            m: {k: z.tolist() for k, z in b.items()} for m, b in bounds_cache.items()
        }
    return result


def trajectory(rows, x):
    y = keys(rows)
    hist = [grade_native(features(v, y), i == 79) for i, v in enumerate(x)]
    out = {}
    for d in DOMAINS:
        valid = [h[d]["pass"] for h in hist]
        out[d] = {
            "first": next((j for j, v in enumerate(valid) if v), None),
            "sustained": next((j for j in range(80) if all(valid[j:])), None),
        }
    return {"sites": hist, "crossing": out}


def audit(root):
    seen = p.history()
    trials = {}
    for name in p.SEEDS.values():
        rows, x, hashes = native(root / name)
        trials[name] = trajectory(rows, x) | {"hashes": hashes}
    return {
        "disjoint": len(seen),
        "observations": 80 * 2 * 1536,
        "trials": trials,
        "confirmed": [
            d
            for d in DOMAINS
            if all(t["sites"][-1][d]["pass"] for t in trials.values())
        ],
    }


if __name__ == "__main__":
    print(json.dumps(audit(Path(__file__).parent), indent=2, allow_nan=False))
