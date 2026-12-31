"""Compare unrestricted effects to mediated wording transfers through layer 35 head 7."""

import json
from collections import Counter
from math import comb

import numpy as np

from experiments.cale import full
from experiments.cale import pivot_littoral_report as intervals
from experiments.cale import pivot_strait_report as core
from experiments.cale import pivot_waypoint as p
from experiments.cale import pivot_waypoint_data as data
from experiments.cale.causal_stats import check

INDEX = {k: i for i, k in enumerate(p.ARMS)}
SIGNS = np.array([(-1) ** (q + k + (site == 58)) for q, k, site in p.prev.TERMS])
TAIL = np.array(
    [
        [sum(comb(n, k) for k in range(v, n + 1)) / 2**n for v in range(97)]
        for n in range(97)
    ]
)


def lead(y, col):
    # Same cue direction within both wordings and all four source conditions.
    check(y.shape == (2, len(p.ARMS), 9, 96, 2, 8), "joint wording layout")
    a = y[:, :, 1:, :, :, 0].astype(float) - y[:, :, 1:, :, :, col]
    return (a * SIGNS[None, None, :, None, None]).sum(2)


def resolve(f, layer, site, way, route):
    arm = f"{layer}.{site}.{way}."
    if route != "open" and layer == 35:
        # Only 58+61 touches late KV here. A word swap at 35 cannot
        # change late KV without a further attention layer.
        if (site == "late") == (route == "only"):
            return f[INDEX[arm + "open"]]
        return f[INDEX["home" if way == "put" else "away"]]
    return f[INDEX[arm + route]]


def contrasts(f):
    home, away = f[:2]
    total = home - away
    result = {"home": home, "away": -away, "total": total}
    for i, s in p.PATCHES:
        for route in p.ROUTES if s in ("late", "word") else ("open",):
            a = resolve(f, i, s, "put", route)
            b = resolve(f, i, s, "back", route)
            put, back = home - a, b - away
            points = (put, back, put - total / 2, back - total / 2, -a, b)
            for label, x in zip(p.FIELDS, points, strict=True):
                result[f"{i}.{s}.{route}.{label}"] = x
    for i in p.LAYERS:
        for s in ("word", "late"):
            for side in ("put", "back"):
                key = f"{i}.{s}.{side}."
                live, closed, only = (
                    result[f"{i}.{s}.{route}.{side}"] for route in p.ROUTES
                )
                for ctl in p.COMPARE:
                    result[key + ctl] = live - result[f"{i}.{ctl}.open.{side}"]
                result[key + "blocked"] = live - closed
                result[key + "halfBlocked"] = live / 2 - closed
                result[key + "onlyVsRest"] = only - closed
    check(tuple(result) == p.KEYS, "contrast family")
    return np.stack(list(result.values()))


def signed(matrix, eligible):
    check(
        matrix.shape == (len(p.KEYS), 96) and np.isfinite(matrix).all(), "paired tests"
    )
    direction = np.sign(matrix).astype(int)
    n = np.count_nonzero(direction, axis=1)
    quarters = direction.reshape(-1, 4, 24).sum(2)
    means = matrix.mean(1)
    pos = (direction > 0).sum(1)
    decisions = {}
    for label, k, sign in (("positive", pos, 1), ("negative", n - pos, -1)):
        ok = (
            eligible
            & ((quarters * sign).min(1) > 0)
            & (means * sign > 0)
            & (TAIL[n, k] < 0.025 / p.FAMILY)
        )
        decisions[label] = [
            key for key, passed in zip(p.KEYS, ok, strict=True) if passed
        ]
    decisions["counts"] = np.column_stack((pos, n - pos, quarters)).tolist()
    decisions["mean"] = means.tolist()
    return decisions


def judge(a, tests):
    passed = set(tests["positive"])
    base = a[0] > 0 > a[1] and "home" in passed
    complete = base and {"total", "away"} <= passed
    gates = {"baseline": bool(base), "full": bool(complete)}
    for i, s in p.PATCHES:
        key = f"{i}.{s}"
        focus = s in ("word", "late")
        for route in p.ROUTES if focus else ("open",):
            gates[key + "." + route] = bool(
                complete and all(f"{key}.{route}.{term}" in passed for term in p.FIELDS)
            )
        if not focus:
            continue
        gates[key + ".controls"] = gates[key + ".open"] and all(
            f"{key}.{side}.{ctl}" in passed
            for side in ("put", "back")
            for ctl in p.COMPARE
        )
        gates[key + ".mediated"] = (
            gates[key + ".controls"]
            and gates[key + ".only"]
            and all(
                f"{key}.{side}.{term}" in passed
                for side in ("put", "back")
                for term in ("blocked", "halfBlocked", "onlyVsRest")
            )
        )
    return [k for k, ok in gates.items() if ok]


def analyze(pair, valid):
    values = contrasts(pair[0] - pair[1])
    decisions = []
    for sub in (None, 0, 1):
        raw = pair[:, 0].mean(2) if sub is None else pair[:, 0, :, sub]
        a = raw.mean(1).tolist()
        matrix = values.mean(2) if sub is None else values[:, :, sub]
        tests = signed(matrix, valid)
        decisions.append({"original": a, "gates": judge(a, tests), **tests})
    return decisions, values.mean(2)


def row(live, jobs, part, start, q):
    # One item always owns both placements, both prompts and both questions.
    i = start + q
    b, c, _, _ = part.indices(i)
    original = []
    for k in range(start, start + 4):
        y = data.join([np.asarray(records[k]["scores"][:1]) for records in jobs])[0]
        original.extend(data.placement(y[:, z]) for z in (0, 1))
    valid = all(r["ok"] for r in original)
    y = np.stack([data.join([shard[k] for shard in live]) for k in (i, i + 2)])
    common = data.wins(y[:, 0, 0]).all(0)
    tied = np.stack(
        [
            np.asarray([job[k]["tied"] for job in jobs])
            .reshape(3, 32, 2)
            .transpose(1, 0, 2)
            .reshape(96, 2)
            for k in (i, i + 2)
        ]
    )
    same = y[0, 0, 0, :, :, 3] == y[1, 0, 0, :, :, 3]
    shared = common & same & ~tied.any(0)
    info = {
        "context": part.part,
        "block": b,
        "cue": q,
        "panel": c,
        "baseline": original,
        "valid": valid,
        "common": int(common.sum()),
        "shared": int(shared.sum()),
        "tied": int((common & tied.any(0)).sum()),
        "tests": {},
    }
    x = {}
    for name, col in zip(p.OUTCOMES, (1, 6, 7), strict=True):
        a = lead(y, col)
        if col != 1:
            a *= common
        info["tests"][name], x[name] = analyze(a, valid)
    events = [data.transition(v[:, 0]) for v in y]
    direct = [
        data.transition(data.join([np.asarray(r[k]["scores"]) for r in jobs]))
        for k in (i, i + 2)
    ]
    info["live"] = data.events(events, p.ARMS)
    info["direct"] = data.events(direct, data.LABELS)
    return info, x, events, direct


def summary(items, draws):
    rows = [a[0] for a in items]
    common = sum(r["common"] for r in rows)
    out = {
        "cells": len(rows),
        "valid": sum(r["valid"] for r in rows),
        "pairs": len(rows) * 192,
        "common": common,
        "shared": sum(r["shared"] for r in rows),
        "tied": sum(r["tied"] for r in rows),
    }
    for name in p.OUTCOMES:
        tests = [r["tests"][name] for r in rows]
        pooled = Counter(k for t in tests for k in t[0]["gates"])
        split = Counter(k for t in tests for s in t[1:] for k in s["gates"])
        blocks = [[v[name] for r, v, _, _ in items if r["block"] == b] for b in (0, 1)]
        check(len(blocks[0]) == len(blocks[1]) > 0, "balanced pairing")
        matrix = np.vstack([np.mean(x, axis=0).T for x in blocks])
        limits = intervals.paired_interval(draws, matrix)
        ci = dict(zip(p.KEYS, limits.tolist(), strict=True))
        out[name] = {
            "passed": dict(pooled),
            "split": dict(split),
            "ci": ci,
            "original": np.mean([t[0]["original"] for t in tests], axis=0).tolist(),
        }
        if name != "end":
            out[name]["conditional"] = {
                k: v[1] * out["pairs"] / common for k, v in ci.items()
            }
    out["live"] = data.events([e for _, _, v, _ in items for e in v], p.ARMS)
    out["direct"] = data.events([e for _, _, _, v in items for e in v], data.LABELS)
    return out


def run(root=p.ROOT):
    items = []
    sources = []
    for j in range(2):
        part = p.Shard(j)
        live, jobs, meta = data.traces(root, part)
        sources.append(meta)
        for start in range(0, p.CELLS, 4):
            items.extend(row(live, jobs, part, start, q) for q in range(2))
        del jobs, live
    check(
        all(
            sources[0][k] == sources[1][k]
            for k in ("weights", "projection", "ranking", "packs", "factors")
        ),
        "same model",
    )
    primary = [x for x in items if x[0]["panel"] != 1]
    draws = core.draws(p)
    count = sum(
        len(t["counts"]) * 2
        for r, _, _, _ in items
        for selection in r["tests"].values()
        for t in selection
    )
    check(len(primary) == 16 and count == p.TAILS, "complete family")
    return {
        "sources": sources,
        "directions": count,
        "keys": p.KEYS,
        "rows": [x[0] for x in items],
        "primary": summary(primary, draws),
        "panels": [
            summary([v for v in items if v[0]["panel"] == c], draws) for c in range(3)
        ],
        "backgrounds": [
            summary([v for v in primary if v[0]["context"] == j], draws)
            for j in range(2)
        ],
    }


if __name__ == "__main__":
    d = core.old.stable(run())
    full.atomic(
        p.ROOT / "pivot-waypoint.json",
        json.dumps(d, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n",
    )
    out = d["primary"]
    print("original cells", out["valid"], "shared wins", out["common"])
    for k in p.OUTCOMES:
        counts = out[k]["passed"]
        print(
            k,
            "baseline",
            counts.get("baseline", 0),
            "mediated",
            [(name, v) for name, v in counts.items() if name.endswith(".mediated")],
        )
