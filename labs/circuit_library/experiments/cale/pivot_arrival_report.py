"""Paired error, strict choices and live mediation on the locked 768-list panel."""

from functools import lru_cache
from math import comb

import numpy as np

from experiments.cale import pivot_arrival as p
from experiments.cale import pivot_arrival_verify as verify
from experiments.cale import pivot_crossroads_report as base
from experiments.cale import pivot_relays_report as intervals
from experiments.cale.causal_stats import check

N = 192 * p.COHORTS
WAYS = ("forward", "reverse")
AXES = (*WAYS, "contrast")
TESTED = tuple(k for k in p.MODES if k not in ("m0", "m31", "rot11", "undo"))
EDGES = {f"{a}>{b}": (a, b) for a, b in p.COMPARISONS}


@lru_cache(maxsize=4096)
def tail(k, n):
    return sum(comb(n, i) for i in range(k, n + 1)) / (1 << n)


def sign(delta):
    check(delta.shape == (N,) and np.isfinite(delta).all(), "one contrast per list")
    pos, neg = int((delta > 0).sum()), int((delta < 0).sum())
    n = pos + neg
    groups = delta.reshape(4, 192).mean(1)
    prob = tail(pos, n)
    ok = (
        n >= 18
        and prob < 0.025 / p.FAMILY
        and groups.min() >= 0
        and groups.reshape(2, 2).sum(1).min() > 0
    )
    return {
        "positive": pos,
        "negative": neg,
        "p": prob,
        "cohorts": groups.tolist(),
        "supported": n >= 18,
        "pass": bool(ok),
    }


def draws():
    rng = np.random.default_rng(p.SEED)
    return np.hstack(
        [rng.multinomial(96, np.full(96, 1 / 96), size=p.DRAWS) for _ in range(8)]
    ).astype(float)


def by_list(v):
    check(len(v) == N, "list count")
    return v.reshape(N, -1).sum(1)


def compare(values):
    return {name: sign(values[x] - values[y]) for name, (x, y) in EDGES.items()}


def contributions(d):
    # Descriptive averages over the 24 possible replacement orders.
    r = [d[f"w{i}"]["value"] for i in range(16)]
    means = []
    for bit in (1, 2, 4, 8):
        means.append(
            sum(
                (r[m | bit] - r[m]) / (4 * comb(3, m.bit_count()))
                for m in range(16)
                if not m & bit
            )
        )
    check(abs(sum(means) - (r[15] - r[0])) < 1e-8, "marginal sum")
    return means


def axis(scores, den, boot, paired=True):
    gain = {k: den - by_list(err**2) for k, err in scores.items()}
    results = intervals.values(gain, den, boot)
    return {
        "scores": results,
        "marginal": contributions(results),
        "over": {k: sign(2 * gain[k] - den) for k in TESTED},
        "lead": compare(gain) if paired else {},
    }


def metric(left, right, f, r, j, boot):
    def gap(z):
        return z[..., 0] - z[..., j]

    a, b = gap(left), gap(right)
    delta = b - a
    den = by_list(delta**2)
    forward = {k: gap(v) - b for k, v in f.items()}
    reverse = {k: gap(v) - a for k, v in r.items()}
    contrast = {k: forward[k] - reverse[k] for k in p.MODES}
    check(
        np.array_equal(contrast["m0"], -2 * delta) and not contrast["m31"].any(),
        "reverse sign",
    )
    return {
        "forward": axis(forward, den, boot),
        "reverse": axis(reverse, den, boot),
        "contrast": axis(contrast, den, boot, False),
        "den": float(den.sum()),
    }


def winner(z):
    return np.where(z[..., 5] > z[..., 6], z[..., 3].astype(int), -1)


def events(x, y, u, v):
    move = (x >= 0) & (y >= 0) & (x != y)
    hit = move & (u == y) & (v == x)
    extra = ~move & (
        ((x >= 0) & (u >= 0) & (x != u)) | ((y >= 0) & (v >= 0) & (y != v))
    )
    tied = (x < 0) | (y < 0)
    miss = move & ~hit
    return {
        "move": move,
        "hit": hit,
        "extra": extra,
        "missTie": miss & ((u < 0) | (v < 0)),
        "missStrict": miss & (u >= 0) & (v >= 0),
        "extraTie": extra & tied,
        "extraStable": extra & ~tied,
        "mismatch": (u != y) | (v != x),
    }


def pair(before, after):
    return [int((~before & after).sum()), int((before & ~after).sum())]


def choices(left, right, f, r):
    x, y = winner(left), winner(right)
    rows, utility, masks = {}, {}, {}
    for k in p.MODES:
        u, v = winner(f[k]), winner(r[k])
        e = events(x, y, u, v)
        masks[k] = e
        utility[k] = by_list(e["hit"]) - by_list(e["extra"])
        row = rows[k] = {key: int(z.sum()) for key, z in e.items()}
        for way, start, end, to, out, z, baseline in (
            ("forward", x, y, right, u, f[k], left),
            ("reverse", y, x, left, v, r[k], right),
        ):
            win = base.stats.wins(z)
            target = base.stats.wins(to)
            begin = base.stats.wins(baseline)
            row[way] = {
                "wins": int(win.sum()),
                "ties": int((out < 0).sum()),
                "matched": int((e["move"] & (out == end)).sum()),
                "added": int(
                    (~e["move"] & (start >= 0) & (out >= 0) & (start != out)).sum()
                ),
                "lostStart": int((begin & ~win).sum()),
                "gainedStart": int((~begin & win).sum()),
                "lostTarget": int((target & ~win).sum()),
                "gainedTarget": int((~target & win).sum()),
                "winnerDiff": int((out != end).sum()),
            }
        check(
            row["hit"] + row["missTie"] + row["missStrict"] == row["move"]
            and row["extraTie"] + row["extraStable"] == row["extra"],
            "strict partition",
        )
    audit = {
        name: pair(masks[b]["hit"], masks[a]["hit"])
        + pair(masks[b]["extra"], masks[a]["extra"])
        for name, (a, b) in EDGES.items()
    }
    return (
        {"rows": rows, "changes": audit, "tests": compare(utility)},
        utility,
        by_list(e["move"]),
    )


def eligibility(y):
    return [base.eligibility([group]) for group in np.split(y, p.COHORTS)]


def summary(y, audit, boot):
    check(y.shape == (2, len(p.ARMS), N, 2, 2, 2, 2, 9), "layout")
    pooled = {k: np.zeros(N, dtype=int) for k in p.MODES}
    moves = np.zeros(N, dtype=int)
    cells = {}
    for c, data in enumerate(y, 1):
        z = dict(zip(p.ARMS, data, strict=True))
        for bg, (l, h) in p.PAIRS.items():
            x, y1 = z[l], z[h]
            f, r = ({k: z[k + "." + s] for k in p.MODES} for s in (l, h))
            ch, u, m = choices(x, y1, f, r)
            moves += m
            for k in p.MODES:
                pooled[k] += u[k]
            cells[str(c) + bg] = {
                "low": eligibility(x),
                "high": eligibility(y1),
                "choice": ch,
                "near": metric(x, y1, f, r, 1, boot),
                "far": metric(x, y1, f, r, 2, boot),
            }
    ok = all(
        a["eligible"]
        for cell in cells.values()
        for way in ("low", "high")
        for a in cell[way]
    )
    metrics = [v[rival] for v in cells.values() for rival in ("near", "far")]
    axes = [m[side] for m in metrics for side in AXES]
    passed = [
        key
        for key in EDGES
        if ok and all(m[way]["lead"][key]["pass"] for m in metrics for way in WAYS)
    ]
    blocks = [
        i for i in p.BLOCKS if f"w{i}>m3" in passed and f"m11>w{15 - i}" in passed
    ]
    half = [k for k in TESTED if ok and all(a["over"][k]["pass"] for a in axes)]
    tests = compare(pooled)
    intervals95 = np.quantile(
        boot @ np.stack([pooled[a] - pooled[b] for a, b in EDGES.values()]).T / N,
        [0.025, 0.975],
        axis=0,
    )
    for i, key in enumerate(EDGES):
        a, b = EDGES[key]
        tests[key].update(
            interval=intervals95[:, i].tolist(),
            difference=int((pooled[a] - pooled[b]).sum()),
        )
    count = (
        sum(len(a["over"]) + len(a["lead"]) for a in axes)
        + len(tests)
        + sum(len(z["choice"]["tests"]) for z in cells.values())
    )
    check(count == 1182 and count <= p.FAMILY, "planned contrasts")
    primary = [k for k, v in tests.items() if ok and v["pass"]]
    common = [
        k
        for k in primary
        if all(z["choice"]["tests"][k]["pass"] for z in cells.values())
    ]
    exact = [
        k
        for k in p.MODES
        if moves.any()
        and all(
            row["move"] == row["hit"] and not row["extra"]
            for z in cells.values()
            for row in [z["choice"]["rows"][k]]
        )
    ]
    check(not moves.any() or "m31" in exact, "strict closure")
    return {
        "spec": p.spec(),
        "audit": audit,
        "eligible": ok,
        "cells": cells,
        "testCount": count,
        "moves": [int(moves.sum()), int((moves > 0).sum())],
        "score": passed,
        "blocks": blocks,
        "half": half,
        "choice": tests,
        "primary": primary,
        "common": common,
        "exact": exact,
    }


def run(root=p.ROOT):
    return summary(*verify.collect(root), draws())


if __name__ == "__main__":
    doc = run()
    base.stats.write(p.ROOT / "pivot-arrival.json", doc)
    print(
        {k: v for k, v in doc.items() if k not in ("spec", "audit", "cells", "choice")}
    )
