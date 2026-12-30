"""Distinguish precision rescue from prediction of unchanged BF16 endpoints."""

import json
from collections import defaultdict
from itertools import permutations

import numpy as np

from experiments.cale import pivot_beech_effects as paired
from experiments.cale import pivot_mango as p
from experiments.cale import pivot_mango_data as data
from experiments.cale.causal_stats import check
from experiments.cale.pivot_kiwi_report import fit

LABELS = {0: "native", 1: "projection", 2: "write", 4: "mix", 8: "head", 15: "all"}
SCENARIOS = (*range(16), "round", "exact", "live_head", "live")
SIGNS = {"pos": 1, "neg": -1}


def gap(rows):
    return rows[..., 1] - rows[..., 0]


def quantities(z):
    cube = z["cube"]
    endpoints = gap(cube)
    y = endpoints[:, :, 1] - endpoints[:, :, 0]
    obs = {j: y[:, j] for j in range(16)}
    obs["live"] = gap(z["live"]) - endpoints[:, 0, 0]
    obs["live_head"] = gap(z["live_head"]) - endpoints[:, 8, 0]
    estimates = {k: y[:, 15] for k in obs}
    for k in ("round", "exact"):
        obs[k] = obs[0]
    estimates["round"] = gap(z["round"]) - endpoints[:, 0, 0]
    estimates["exact"] = gap(z["exact"][:, 1]) - gap(z["exact"][:, 0])
    err = {k: obs[k] - estimates[k] for k in SCENARIOS}
    return obs, estimates, err


def increments(y, est):
    changes = {
        k: y[a] - y[b]
        for k, a, b in zip(p.STAGES, p.CHAIN[1:], p.CHAIN[:-1], strict=True)
    }
    changes["rounding"] = est["exact"] - y[8]
    changes["matmul"] = y[0] - est["exact"]
    check(
        np.allclose(sum(changes[k] for k in p.STAGES), y[0] - y[15], atol=1e-10, rtol=0)
        and np.allclose(
            changes["rounding"] + changes["matmul"], changes["head"], atol=1e-10, rtol=0
        ),
        "error closure",
    )
    return changes


def allocation(err):
    # Average reduction in squared error across all 24 upgrade orders.
    mse = {m: err[m] ** 2 for m in range(16)}
    changes = {s: np.zeros_like(mse[0]) for s in p.STAGES}
    for order in permutations(range(4)):
        mask = 0
        for j in order:
            added = mask | (1 << j)
            changes[p.STAGES[j]] += (mse[mask] - mse[added]) / 24
            mask = added
    check(
        np.allclose(sum(changes.values()), mse[0], atol=1e-12, rtol=1e-10), "allocation"
    )
    return changes


def contrasts(errors, eligible):
    out = {}
    for k, (a, b) in p.PAIRS.items():
        diff = abs(errors[b]) - abs(errors[a])
        out[k] = {"mean_gain": float(diff.mean()), "eligible": eligible}
        for label, sign in SIGNS.items():
            trial = paired.sign(sign * diff, p.FAMILY)
            out[k][label] = {**trial, "pass": bool(eligible and trial["pass"])}
    return out


def rms(x):
    return float(np.sqrt(np.mean(x * x)))


def label(k):
    return LABELS.get(k, str(k))


def summarize(parts):
    check(len(parts) == 4, "all wordings")
    z = {k: np.concatenate([w[k] for w in parts]) for k in parts[0]}
    check(z["cube"].shape == (384, 16, 2, 2), "complete stems")
    obs, est, err = quantities(z)
    steps = increments(obs, est)
    shares = allocation(err)
    scale = rms(obs[0])
    profiles = {
        label(k): {
            **fit(obs[k], est[k]),
            "rms": rms(err[k]),
            "fixed": rms(err[k]) / scale if scale else None,
        }
        for k in SCENARIOS
    }
    # Four rows for a stem remain together in all draws.
    curves = {
        **{"sse." + label(k): err[k] ** 2 for k in SCENARIOS},
        **{"allocation." + k: v for k, v in shares.items()},
        **{"step." + k: v**2 for k, v in steps.items()},
        **{
            "gain." + name: abs(err[b]) - abs(err[a])
            for name, (a, b) in p.PAIRS.items()
        },
    }
    intervals = paired.intervals(
        [{k: v.reshape(4, 96)[i] for k, v in curves.items()} for i in range(4)],
        seed=p.SEED,
    )
    mse = float(np.mean(err[0] ** 2))
    return {
        "results": profiles,
        "intervals": intervals,
        "increments": {k: rms(x) for k, x in steps.items()},
        "allocation": {
            k: float(x.mean() / mse) if mse else None for k, x in shares.items()
        },
        "unrounded_max": float(
            abs(z["delta"] - (z["cube"][:, 15, 1] - z["cube"][:, 15, 0])).max()
        ),
        "endpoint_disagreements": int(np.count_nonzero(z["exact"] != z["cube"][:, 0])),
        "blind_equal": int(np.count_nonzero(est["round"] == obs[0])),
        "signal_rms": scale,
    }


def frame(jobs, i, g, k):
    def read(*keys):
        return data.read(jobs, i, "routes", g, *keys)

    z = {name: read("runs", k, name) for name in data.SHAPES}
    j = int(p.CHANNELS[g][2] == "db")
    z["live"] = read("scores", k + "_live")[..., [j, j + 2]]
    return z


def main(root=p.ROOT):
    jobs, meta = data.load(root)
    pooled, by_case = defaultdict(list), defaultdict(list)
    frames, checks = {}, {}
    n = 0
    for i in range(32):
        panel = p.PANELS[i // 8]
        f = p.FRAMES[i % 8]
        for g in p.CHANNELS:
            _, ctx = data.context(jobs, i, g)
            prefix = ".".join((panel, *f, g))
            checks[prefix] = ctx["baseline"]
            for k in p.MATRICES:
                z = frame(jobs, i, g, k)
                for j, c in enumerate(panel[:2]):
                    part = {name: v[:, j] for name, v in z.items()}
                    case = ".".join((c, f[-1], g, k))
                    pooled[panel + "." + case].append(part)
                    tests = contrasts(
                        quantities(part)[2], bool(ctx["baseline"]["eligible"])
                    )
                    frames[prefix + "." + k + "." + c] = tests
                    by_case[case].append(tests)
                    n += len(tests) * 2
    check(
        n == 12800 <= p.FAMILY
        and len(by_case) == 80
        and all(len(x) == 8 for x in by_case.values()),
        "test inventory",
    )
    counts = {
        tag: {s: {k: sum(q[k][s]["pass"] for q in v) for k in p.PAIRS} for s in SIGNS}
        for tag, v in by_case.items()
    }
    return {
        **meta,
        "count": n,
        "checks": checks,
        "frames": frames,
        "counts": counts,
        "panels": {tag: summarize(parts) for tag, parts in pooled.items()},
    }


if __name__ == "__main__":
    print(json.dumps(main(), allow_nan=False, separators=(",", ":")))
