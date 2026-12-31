"""Score every corner, compare local necessity and sufficiency, and report interactions."""

import json
from math import comb

import numpy as np

from experiments.cale import full
from experiments.cale import pivot_estuary_report as prior
from experiments.cale import pivot_fjord as p
from experiments.cale import pivot_fjord_verify as verify
from experiments.cale.causal_stats import check

old, interleave = prior.old, prior.interleave


def shapley(g, head):
    # Enumerating all permutations gives weight 1 / (4 * choose(3, |S|)).
    def gap(mask):
        return g[p.arm(head, mask)]

    result = {}
    for k, bit in p.BITS.items():
        result[k] = sum(
            (gap(m) - gap(m | bit)) / (4 * comb(3, m.bit_count()))
            for m in range(16)
            if not m & bit
        )
    check(
        np.allclose(sum(result.values()), gap(0) - gap(15), atol=1e-10, rtol=0),
        "sum of effects",
    )
    return result


def effect(g, h, act):
    a, b = p.contrast(h, act)
    return g[a] - g[b]


def contrast(g, action, ready, geo):
    d = effect(g, 7, action)
    peer = effect(g, 6, action)
    anchor = g[p.arm(7, 15)] if action.startswith("omit") else g["native"]

    def shift(tag):
        return abs(g[action + tag] - anchor)

    within = np.maximum(shift("R"), shift("L"))
    sibling = np.maximum(shift("matched"), abs(peer))
    against = np.maximum(within, sibling)
    between = np.maximum(shift("B"), shift("C"))
    limits = [np.zeros_like(d), within, against, np.maximum(against, between)]
    allowed = [True, geo["within"]["matched"], geo["peer"], geo["between"]["matched"]]
    out = {
        "mean": float(d.mean()),
        "sibling": float(peer.mean()),
        "magnitude": [float(x.mean()) for x in (within, sibling, between)],
    }
    for i, (key, limit) in enumerate(zip(p.TESTS, limits, strict=True)):
        out[key] = {}
        for label, sgn in (("positive", 1), ("negative", -1)):
            t = old.prev.evidence(sgn * d - limit)
            t["passed"] = bool(
                ready
                and all(allowed[: i + 1])
                and t["p"] < 0.025 / p.FAMILY
                and min(t["quarters"]) > 0
                and t["mean"] > 0
            )
            out[key][label] = t
    return out


def decision(table, bar):
    def yes(action):
        return table[action][bar]["positive"]["passed"]

    out = {"whole": yes("whole")}
    for k in p.PARTS:
        out[k] = out["whole"] and yes("put" + k) and yes("omit" + k)
        if k in "QG":
            out[k + "Rows"] = out[k] and yes("off" + k)
    return out


def recovery(scores):
    def wins(key):
        y = scores[key]
        return (y[:, 0] == y[:, 4]) & (y[:, 4] > y[:, 5])

    y = wins("native")
    out = {}
    for h in p.HEADS:
        all_heads = wins(p.arm(h, 15))
        lost = y & ~all_heads
        for k, bit in p.BITS.items():
            restored = wins(p.arm(h, 15 - bit))
            alone = wins(p.arm(h, bit))
            out[str(h) + k] = {
                "lost": int(lost.sum()),
                "back": int((lost & restored).sum()),
                "newLoss": int((y & all_heads & ~restored).sum()),
                "both": int((lost & restored & ~alone).sum()),
            }
    return out


def describe(y, ready, geo):
    g = prior.earlier.gaps(y)
    tests = {act: contrast(g, act, ready, geo[act]) for act in p.ACTIONS}
    effects = {act: effect(g, 7, act) for act in p.ACTIONS}
    for h in p.HEADS:
        for k, v in shapley(g, h).items():
            effects[str(h) + k] = v
        for m in range(16):
            effects[p.arm(h, m)] = g["native"] - g[p.arm(h, m)]
    rec = recovery(y)
    events = {k: old.transitions(y["native"], v) for k, v in y.items()}
    for key, t in rec.items():
        check(
            t["lost"] - t["back"] + t["newLoss"]
            == events[p.arm(int(key[0]), 15 - p.BITS[key[1]])]["lost"],
            "paired restoration",
        )
    return {
        "tests": tests,
        "verdict": {bar: decision(tests, bar) for bar in p.TESTS},
        "means": {k: float(v.mean()) for k, v in effects.items()},
        "events": events,
        "recovery": rec,
    }, effects


def cell(jobs, i, z):
    b, c, w, q = p.indices(i)

    def read(j, key, arm):
        return interleave([worker[j][key][arm] for worker in jobs], z)

    def baseline(j):
        m = old.metrics(read(j, "live", "native"))
        return {
            "quarters": (m[:, 2] > 0).reshape(4, -1).sum(1).tolist(),
            "means": m[:, 2].reshape(4, -1).mean(1).tolist(),
            "ok": old.prev.prior.eligible(m),
        }

    original = baseline(i)
    ready = original["ok"] and baseline(i ^ 1)["ok"]
    geo = verify.geometry([x[i] for x in jobs], z)
    row = {
        "row": i,
        "placement": z,
        "block": b + 1,
        "context": c,
        "word": p.LABELS[w],
        "code": p.CODES[c][z],
        "cue": ("first", "last")[q],
        "original": original,
        "eligible": ready,
        "geometry": geo,
    }
    effects = {}
    for mode in p.READS:
        grid = {k: read(i, mode, k) for k in p.NAMES}
        row[mode], effects[mode] = describe(grid, ready, geo)
    return row, effects


def summary(panel, weights):
    rows = [r for r, _ in panel]
    check([x["block"] for x in rows] == [1] * 8 + [2] * 8, "blocks")
    out = {"eligible": sum(r["eligible"] for r in rows)}
    effects = {}
    for mode in p.READS:
        v = [r[mode] for r in rows]

        def totals(key, v=v):
            return {
                name: {k: sum(row[key][name][k] for row in v) for k in fields}
                for name, fields in v[0][key].items()
            }

        counts = {
            a: {
                bar: {
                    s: sum(t["tests"][a][bar][s]["passed"] for t in v)
                    for s in prior.DIRECTIONS
                }
                for bar in p.TESTS
            }
            for a in p.ACTIONS
        }
        out[mode] = {
            "counts": counts,
            "events": totals("events"),
            "recovery": totals("recovery"),
            "verdict": totals("verdict"),
        }
        for k in v[0]["means"]:
            effects[mode + "." + k] = np.hstack(
                [
                    np.mean([data[mode][k] for _, data in block], 0)
                    for block in (panel[:8], panel[8:])
                ]
            )
    for k in rows[0]["live"]["means"]:
        effects["mlp." + k] = effects["live." + k] - effects["fixed." + k]
    matrix = np.column_stack(list(effects.values()))
    check(matrix.shape[0] == 192 and np.isfinite(matrix).all(), "paired resampling")
    out["ci"] = dict(zip(effects, old.interval(weights, matrix).tolist(), strict=True))
    return out


def weights():
    rng = np.random.default_rng(p.SEED)
    return (
        np.hstack(
            [rng.multinomial(96, np.full(96, 1 / 96), size=p.DRAWS) for _ in range(2)]
        )
        / 192
    )


def run(root=p.ROOT):
    jobs, doc = verify.load(root)
    cells = [cell(jobs, i, z) for i in range(p.CELLS) for z in (0, 1)]
    doc["rows"] = [t[0] for t in cells]
    w = weights()
    doc["summary"] = [
        summary([x for x in cells if x[0]["context"] == c], w) for c in range(3)
    ]
    count = sum(
        len(t[bar])
        for row in doc["rows"]
        for read in p.READS
        for t in row[read]["tests"].values()
        for bar in p.TESTS
    )
    check(count == p.TAILS, "tests")
    return doc


if __name__ == "__main__":
    data = old.stable(run())
    full.atomic(
        p.ROOT / "pivot-fjord.json",
        json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n",
    )
    for i, section in enumerate(data["summary"]):
        print(
            i,
            section["eligible"],
            section["live"]["verdict"]["peer"],
            section["fixed"]["verdict"]["peer"],
        )
