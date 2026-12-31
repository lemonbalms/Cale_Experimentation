"""Pre-specified paired thresholds, cross-list direction tests and strict recovery."""

import json

import numpy as np

from experiments.cale import full
from experiments.cale import pivot_estuary as p
from experiments.cale import pivot_estuary_verify as verify
from experiments.cale import pivot_tributary_report as earlier
from experiments.cale.causal_stats import check

interleave = earlier.interleave
old = earlier.old
LOCAL = {
    "erase": ("native", "mid"),
    "reverse": ("mid", "flip"),
    "bare": ("plus", "cut"),
    "common": ("mid", "cut"),
    "mask": ("native", "cut"),
    "reinsert": ("omit", "all"),
}
CROSS = {"identity": ("same", "reversed"), "novelOrder": ("novel", "novelRev")}
DIRECTIONS = ("positive", "negative")
CONTROLS = ("R", "6", "B")
NATIVE_NAMES = (
    *p.FACTORS,
    "all",
    "omit",
    *(k + s for k in p.SOURCES for s in ("P", "N")),
)


def signed(g, k, suffix=""):
    if k in LOCAL:
        a, b = LOCAL[k]
        return g[a] - g[b]
    if k in CROSS:
        a, b = CROSS[k]
        return (signed(g, a, suffix) - signed(g, b, suffix)) / 2
    return g[k + suffix + "P"] - g[k + suffix + "N"]


def dependencies(key):
    if key in LOCAL:
        return ("home",)
    return CROSS.get(key, (key,))


def comparison(g, k, ready, geometry):
    def comparator(t):
        if k in LOCAL:
            return np.maximum(*(abs(g["home" + t + s] - g["mid"]) for s in ("P", "N")))
        return abs(signed(g, k, t))

    local, peer, active = [comparator(t) for t in CONTROLS]
    worse = np.maximum(local, peer)
    bars = (np.zeros_like(local), local, worse, np.maximum(worse, active))
    keys = dependencies(k)
    ok = all(ready[t] for t in keys)
    matched = all(geometry[t]["matched"] for t in keys)
    d = signed(g, k)
    rec = {
        "mean": float(d.mean()),
        "eligible": ok,
        "matched": matched,
        "penalties": [float(x.mean()) for x in (local, peer, active)],
    }
    for name, limit in zip(p.BARS, bars, strict=True):
        rec[name] = {}
        for sign, label in zip((1, -1), DIRECTIONS, strict=True):
            t = old.prev.evidence(sign * d - limit)
            t["passed"] = bool(
                ok
                and (matched or name == "raw")
                and t["mean"] > 0
                and min(t["quarters"]) > 0
                and t["p"] < 0.025 / p.FAMILY
            )
            rec[name][label] = t
    return rec


def decision(records, bar):
    def win(k, sign="positive"):
        return records[k][bar][sign]["passed"]

    ordered = win("erase") and win("reverse")
    return {
        "ordered": ordered,
        "restored": ordered and win("reinsert"),
        "necessary": ordered and win("mask"),
        "signedAlone": win("bare"),
        "content": win("same") and win("reversed", "negative") and win("identity"),
        "generalCue": all(win(k) for k in p.DONORS),
    }


def recovery(y):
    def hit(k):
        u = y[k]
        return (u[:, 0] == u[:, 4]) & (u[:, 4] > u[:, 5])

    a = hit("native")
    pairs = {
        "omit": "all",
        "mid": "flip",
        "plus": "cut",
        **{k + "P": "flip" for k in (*p.SOURCES, "same6", "sameR", "sameB")},
    }
    out = {}
    for key, changed in pairs.items():
        b, c = hit(changed), hit(key)
        out[key] = {
            "lost": int((a & ~b).sum()),
            "back": int((a & ~b & c).sum()),
            "newLoss": int((a & b & ~c).sum()),
        }
    return out


def describe(y, ready, geo):
    gaps = earlier.gaps(y)
    aux = {k: x[:, 6] - x[:, 7] for k, x in y.items()}
    records = {k: comparison(gaps, k, ready, geo) for k in p.CONTRASTS}
    for k, r in records.items():
        r["selectedRows"] = float(signed(aux, k).mean())
    verdict = {bar: decision(records, bar) for bar in p.BARS}
    events = {k: old.transitions(y["native"], v) for k, v in y.items()}
    pairs = recovery(y)
    for k, v in pairs.items():
        check(
            v["lost"] - v["back"] + v["newLoss"] == events[k]["lost"],
            "recovered inputs",
        )
    measures = {k: signed(gaps, k) for k in p.CONTRASTS}
    check(
        np.array_equal(measures["erase"] + measures["common"], measures["mask"]),
        "factor sum",
    )
    for k in NATIVE_NAMES:
        measures["arm." + k] = gaps[k] - gaps["native"]
    measures["interaction"] = measures["erase"] - measures["bare"]
    measures["withoutCommon"] = gaps["cut"] - gaps["minus"]
    return {
        "events": events,
        "recovery": pairs,
        "tests": records,
        "verdict": verdict,
        "means": {k: float(v.mean()) for k, v in measures.items()},
    }, measures


def cell(jobs, i, z, originals):
    b, c, w, q = p.indices(i)

    def ready(key):
        u = i if key == "home" else p.donor(i, key.startswith("novel"))
        v = z ^ (key in ("reversed", "novelRev"))
        return all(originals[2 * j + v]["ok"] for j in (u, u ^ 1)) and all(
            originals[2 * j + z]["ok"] for j in (i, i ^ 1)
        )

    ok = {key: ready(key) for key in p.SOURCES}
    geo = verify.geometry([x[i] for x in jobs], z)
    row = {
        "row": i,
        "block": b + 1,
        "context": c,
        "placement": z,
        "word": p.LABELS[w],
        "code": p.CODES[c][z],
        "cue": ("first", "last")[q],
        "ready": ok,
        "geometry": geo,
    }
    data = {}
    for read in p.READS:
        y = {k: interleave([t[i][read][k] for t in jobs], z) for k in p.NAMES}
        row[read], d = describe(y, ok, geo)
        data[read] = d
    return row, data


def group(panel, weights):
    rows = [v[0] for v in panel]
    check(
        len(rows) == 16 and [x["block"] for x in rows] == [1] * 8 + [2] * 8,
        "two blocks",
    )
    out = {"eligible": {k: sum(r["ready"][k] for r in rows) for k in p.SOURCES}}
    stats = {}
    for read in p.READS:
        records = [r[read] for r in rows]

        def totals(key, records=records):
            return {
                k: {f: sum(r[key][k][f] for r in records) for f in item}
                for k, item in records[0][key].items()
            }

        counts = {
            k: {
                bar: {
                    side: sum(r["tests"][k][bar][side]["passed"] for r in records)
                    for side in DIRECTIONS
                }
                for bar in p.BARS
            }
            for k in p.CONTRASTS
        }
        out[read] = {
            "events": totals("events"),
            "recovery": totals("recovery"),
            "counts": counts,
            "verdict": totals("verdict"),
        }
        for k in records[0]["means"]:
            stats[read + "." + k] = np.hstack(
                [
                    np.mean([d[read][k] for _, d in part], 0)
                    for part in (panel[:8], panel[8:])
                ]
            )
    for k in rows[0]["live"]["means"]:
        stats["mlp." + k] = stats["live." + k] - stats["fixed." + k]
    matrix = np.column_stack(list(stats.values()))
    check(matrix.shape[0] == 192 and np.isfinite(matrix).all(), "stem bootstrap")
    out["ci"] = dict(zip(stats, old.interval(weights, matrix).tolist(), strict=True))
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
    originals = []
    for i in range(p.CELLS):
        for z in (0, 1):
            y = interleave([j[i]["live"]["native"] for j in jobs], z)
            # Classify errors against the actual recipient or donor letters.
            margin = old.metrics(y)[:, 2].reshape(4, 24)
            wins = (margin > 0).sum(1)
            kinds = dict.fromkeys(("right", "tied", "rival", "other", "outside"), 0)
            for v, word, labels in zip(y, p.words(i), p.rival(i), strict=True):
                letter = chr(int(v[2]) + 33)
                if v[4] == v[5]:
                    kind = "tied"
                elif v[0] == v[4]:
                    kind = "right"
                elif letter == labels[z]:
                    kind = "rival"
                else:
                    kind = "other" if letter in word[z] else "outside"
                kinds[kind] += 1
            check(kinds["right"] == wins.sum(), "native sole wins")
            originals.append(
                {
                    "ok": old.prev.prior.eligible(old.metrics(y)),
                    "quarters": wins.tolist(),
                    "means": margin.mean(1).tolist(),
                    "outcomes": kinds,
                }
            )
    doc["originals"] = originals
    cells = [cell(jobs, i, z, originals) for i in range(p.HOLDOUT) for z in (0, 1)]
    doc["rows"] = [r for r, _ in cells]
    w = weights()
    doc["summary"] = [
        group([x for x in cells if x[0]["context"] == c], w) for c in range(3)
    ]
    count = sum(
        len(v[bar])
        for r in doc["rows"]
        for read in p.READS
        for v in r[read]["tests"].values()
        for bar in p.BARS
    )
    check(count == p.TAILS, "family")
    return doc


if __name__ == "__main__":
    data = old.stable(run())
    full.atomic(
        p.ROOT / "pivot-estuary.json",
        json.dumps(data, allow_nan=False, separators=(",", ":"), sort_keys=True) + "\n",
    )
    for i, s in enumerate(data["summary"]):
        print(
            i,
            s["eligible"],
            s["live"]["verdict"]["peer"],
            s["fixed"]["verdict"]["peer"],
        )
