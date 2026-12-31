"""Test the predicted routes against all fixed competitors and actual decisions."""

import json
import sys
from math import comb

import numpy as np

from experiments.cale import full
from experiments.cale import pivot_neighbor as p
from experiments.cale import pivot_neighbor_verify as verify
from experiments.cale import pivot_strait_report as old
from experiments.cale.causal_stats import check

METRICS = {"near": 1, "far": 2}
TAU = 0.025 / p.FAMILY


def joined(jobs):
    # Each row is a block/panel/wording/cue. Within rows the job index is
    # the stem index modulo three. Adjacent observations are placements.
    a = np.array([[row["scores"] for row in job["rows"]] for job in jobs])
    check(a.ndim == 5 and a.shape[:2] == (3, 24) and a.shape[-2:] == (64, 9), "joined")
    return (
        a.reshape(3, 2, 3, 2, 2, -1, 32, 2, 9)
        .transpose(5, 1, 6, 0, 2, 4, 7, 3, 8)
        .reshape(-1, 192, 3, 2, 2, 2, 9)
    )


def inputs(root, part, paths):
    prefixes, traces = [], []
    seals = {}
    common = None
    for job in range(3):
        x, seal = verify.prefix(root, part, job)
        seals[f"prefix-{job}.json"] = seal
        info = {
            k: x[k]
            for k in (
                "spec",
                "projection",
                "factors",
                "weights",
                "prior",
                "source",
                "ranking",
            )
        }
        if common is None:
            common = info
        check(info == common, "same checkpoint")
        prefixes.append(x)
        if paths:
            case, h = verify.trace(root, part, job, x, seal)
            seals[f"trace-{job}.json"] = h
            traces.append(case)
    a = joined(prefixes)
    if traces:
        b = joined(traces)
        check(np.array_equal(a[[0, p.DIRECT.index("late")]], b[:2]), "joint replay")
        a = np.concatenate([a, b[2:]])
    return a, dict(common, hashes=seals)


def wins(a):
    return (a[..., 7] == 0) & (a[..., 8] == 1)


def eligibility(base):
    margins = base[..., 0] - np.where(
        base[..., 0] == base[..., 5], base[..., 6], base[..., 5]
    )
    check(np.array_equal(margins > 0, wins(base)), "strict margins")
    hits = (margins > 0).reshape(2, 4, 24, 3, 2, 2, 2).sum(2)
    means = margins.reshape(2, 4, 24, 3, 2, 2, 2).mean(2)
    result = []
    for block, panel, cue, place, word in np.ndindex(2, 3, 2, 2, 2):
        k = block, slice(None), panel, cue, place, word
        q = hits[k]
        result.append(
            {
                "cell": [block, panel, cue, place, word],
                "wins": int(q.sum()),
                "quarters": q.tolist(),
                "means": means[k].tolist(),
                "ok": bool(q.sum() >= 80 and q.min() >= 17 and means[k].min() > 0),
            }
        )
    return result


def sign(x):
    x = np.asarray(x)
    check(x.shape == (192,) and np.isfinite(x).all(), "per-stem contrast")
    pos = int((x > 0).sum())
    neg = int((x < 0).sum())
    n = pos + neg
    tail = sum(comb(n, j) for j in range(pos, n + 1)) / 2**n
    blocks = x.reshape(2, 96).mean(1)
    return {
        "positive": pos,
        "negative": neg,
        "p": tail,
        "means": blocks.tolist(),
        "pass": bool(blocks.min() > 0 and tail < TAU),
    }


def count(a):
    return a.reshape(192, -1).sum(1)


def ratio(a, b, draws):
    # Ratio of sums, with paired denominator and numerator in each draw.
    if b.sum() == 0:
        return {"value": None, "interval": None, "draws": 0}
    den = draws @ b
    values = (draws @ a)[den > 0] / den[den > 0]
    return {
        "value": float(a.sum() / b.sum()),
        "draws": len(values),
        "interval": np.quantile(values, [0.025, 0.975]).tolist()
        if len(values)
        else None,
    }


def outcomes(home, arm):
    orig = wins(home)
    changed = wins(arm)
    asym = orig.sum(-1) == 1
    reversal = asym & (orig != changed).all(-1)
    exact = (
        reversal
        & (home[..., 5] > home[..., 6]).all(-1)
        & (arm[..., 5] > arm[..., 6]).all(-1)
        & (arm[..., 3] == home[..., ::-1, 3]).all(-1)
    )
    lost = orig & ~changed
    gained = ~orig & changed
    both = orig.all(-1)
    return reversal, {
        "pairs": int(asym.size),
        "both": int(both.sum()),
        "asymmetric": int(asym.sum()),
        "won": int(changed.sum()),
        "lost": int(lost.sum()),
        "gained": int(gained.sum()),
        "bothLost": int((both[..., None] & lost).sum()),
        "lostAboveFar": int((lost & (arm[..., 0] > arm[..., 2])).sum()),
        "reverse": int(reversal.sum()),
        "exact": int(exact.sum()),
        "oneChange": int((asym & ((orig != changed).sum(-1) == 1)).sum()),
        "byBlock": count(reversal).reshape(2, 96).sum(1).tolist(),
        "reversalsByCue": reversal.sum((0, 1, 3)).tolist(),
        "ties": int((arm[..., 5] == arm[..., 6]).sum()),
        "targetTopTie": int(((arm[..., 7] == 0) & (arm[..., 8] > 1)).sum()),
        "targetRank": {str(i): int((arm[..., 7] == i - 1).sum()) for i in (1, 2, 3)},
        "targetBelow3": int((arm[..., 7] >= 3).sum()),
    }


def gaps(home, arm, col):
    base = home[..., 0] - home[..., col]
    new = arm[..., 0] - arm[..., col]
    d = base[..., ::-1] - base
    u = new - base
    return (
        count(d * d),
        count(d * d - (u - d) ** 2),
        {
            "mean": float(new.mean()),
            "strictWins": int((new > 0).sum()),
            "lost": int(((base > 0) & (new <= 0)).sum()),
            "gained": int(((base <= 0) & (new > 0)).sum()),
            "swapped": int(
                (((base * new) < 0).all(-1) & (base[..., 0] * base[..., 1] < 0)).sum()
            ),
        },
    )


def compare(y, names, eligible, draws):
    # y order: arm, independent stem, panel, cue, placement, wording, channel.
    home = y[0]
    rev = {}
    signals = {}
    rows = {}
    denom = count(wins(home).sum(-1) == 1)
    for key, arm in zip(names, y, strict=True):
        flip, stats = outcomes(home, arm)
        rev[key] = flip
        stats["rate"] = ratio(count(flip), denom, draws)
        signals[key] = {}
        for metric, col in METRICS.items():
            power, value, detail = gaps(home, arm, col)
            signals[key][metric] = value
            stats[metric] = dict(detail, transfer=ratio(value, power, draws))
        rows[key] = stats
    late = rev["late"]
    difference = {k: sign(count(late) - count(rev[k])) for k in p.SITES if k != "late"}
    result = {
        "eligible": eligible,
        "arms": rows,
        "controls": difference,
        "repeated": eligible and min(rows["late"]["byBlock"]) > 0,
        "superior": eligible and all(v["pass"] for v in difference.values()),
        "cuts": {},
    }
    if len(names) == len(p.DIRECT):
        return result
    for cut in p.CUTS:
        u, v = cut + ".only", cut + ".closed"
        keep = rev[u] & late
        rm = late & ~rev[v]
        both = keep & rm
        tests = {
            "jointMajority": sign(2 * count(both) - count(late)),
            "netMajority": sign(2 * (count(rev[u]) - count(rev[v])) - count(late)),
        }
        routes = {
            "retained": int(keep.sum()),
            "removed": int(rm.sum()),
            "both": int(both.sum()),
            "bothByBlock": count(both).reshape(2, 96).sum(1).tolist(),
            "fraction": ratio(count(both), count(late), draws),
            "decision": {
                "tests": tests,
                "pass": result["repeated"] and all(t["pass"] for t in tests.values()),
            },
        }
        for key in METRICS:
            x = signals["late"][key]
            a, b = signals[u][key], signals[v][key]
            tests = {
                "late": sign(x),
                "only": sign(2 * a - x),
                "closed": sign(x - 2 * b),
                "contrast": sign(a - b),
            }
            routes[key] = {
                "tests": tests,
                "pass": eligible and all(t["pass"] for t in tests.values()),
            }
        result["cuts"][cut] = routes
    return result


def examples(part, y, names):
    # Include every asymmetric pair in order. No filtering on transfer success.
    examples = []
    for stem, panel, q, place in np.ndindex(192, 3, 2, 2):
        if panel == 1:
            continue
        row = y[:, stem, panel, q, place]
        if wins(row[0]).sum() != 1:
            continue
        b, s = divmod(stem, 96)
        w = part.words(12 * b + 4 * panel + q)[s][place]
        effects = {}
        for key, r in zip(names, row, strict=True):
            effects[key] = {
                "winner": r[:, 3].astype(int).tolist(),
                "unique": (r[:, 5] > r[:, 6]).tolist(),
                "near": (r[:, 0] - r[:, 1]).tolist(),
                "far": (r[:, 0] - r[:, 2]).tolist(),
                "strict": wins(r).tolist(),
            }
        examples.append(
            {
                "indices": [stem, panel, q, place],
                "letters": w,
                "target": w[5 * q],
                "arms": effects,
            }
        )
    return examples


def report(root, context, paths):
    part = p.Shard(context)
    y, metadata = inputs(root, part, paths)
    names = p.DIRECT + (p.PATHS[2:] if paths else ())
    criteria = eligibility(y[0])
    eligible = all(t["ok"] for t in criteria if t["cell"][1] != 1)
    draws = old.draws(p)
    main = compare(y[:, :, [0, 2]], names, eligible, draws)
    equal = {
        k: outcomes(y[0, :, 1:2], a[:, 1:2])[1] for k, a in zip(names, y, strict=True)
    }
    cases = examples(part, y, names)
    check(len(cases) == main["arms"]["native"]["asymmetric"], "asymmetric accounting")
    return {
        "context": context,
        "sources": metadata,
        "eligible": criteria,
        "main": main,
        "equal": equal,
        "examples": cases,
    }


def combine(both):
    check(len(both) == 2 and [x["context"] for x in both] == [0, 1], "two backgrounds")
    a, b = both
    check(
        all(
            a["sources"][k] == b["sources"][k]
            for k in ("projection", "factors", "weights", "prior", "source", "ranking")
        )
        and a["sources"]["spec"]["pairs"] == b["sources"]["spec"]["pairs"],
        "common weights",
    )
    check(2 * (5 + len(p.CUTS) * 10) < p.FAMILY, "test multiplicity")
    return {
        "contexts": both,
        "routes": {
            metric: [
                key
                for key in p.CUTS
                if all(r["main"]["cuts"][key][metric]["pass"] for r in both)
            ]
            for metric in ("decision", "near", "far")
        },
    }


def write(path, report):
    full.atomic(
        path,
        json.dumps(
            old.old.stable(report),
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
        + "\n",
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        for k in sys.argv[1:]:
            check(k in ("0", "1"), "context")
            result = report(p.ROOT, int(k), False)
            write(p.ROOT / f"pivot-neighbor-{k}-direct.json", result)
            print(k, result["main"]["arms"]["late"], flush=True)
    else:
        result = combine([report(p.ROOT, j, True) for j in (0, 1)])
        write(p.ROOT / "pivot-neighbor.json", result)
        print(result["routes"], flush=True)
