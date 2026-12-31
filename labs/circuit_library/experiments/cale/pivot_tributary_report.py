"""Paired activation, weight and restoration effects with explicit transfer scopes."""

import json

import numpy as np

from experiments.cale import full
from experiments.cale import pivot_tributary as p
from experiments.cale import pivot_tributary_audit as audit
from experiments.cale.causal_stats import check

old = audit.previous
interleave = old.prev.prior.interleave
SCOPES = {"original": (0, 3), "mixed": (1, 2), "all": (0, 1, 2, 3)}


def effect(g, key, action):
    if action == "omit":
        return g["whole"] - g[key]
    return g[key] - g["native"]


def contrast(g, key, act, valid, geo):
    def change(suffix):
        return effect(g, key + suffix, act)

    d = change("")
    within = np.maximum(abs(change("R")), abs(change("L")))
    between = np.maximum(abs(change("B")), abs(change("C")))
    peer = np.maximum(within, abs(change("Peer")))
    half = abs(g["whole"] - g["native"]) * 0.5
    penalties = {
        "null": within,
        "peer": peer,
        "active": np.maximum(peer, between),
        "half": np.maximum(peer, half),
    }
    out = {
        "mean": float(d.mean()),
        "peerMean": float(change("Peer").mean()),
        "maxWithin": float(within.mean()),
        "maxBetween": float(between.mean()),
    }
    for name, penalty in penalties.items():
        ok = (
            valid
            and geo["within"]["matched"]
            and (name != "active" or geo["between"]["matched"])
        )
        out[name] = {}
        for sign, side in ((1, "positive"), (-1, "negative")):
            t = old.prev.evidence(sign * d - penalty)
            t["passed"] = bool(
                ok
                and min(t["quarters"]) > 0
                and t["mean"] > 0
                and t["p"] < 0.025 / p.FAMILY
            )
            out[name][side] = t
    return out


def decision(contrasts, size, whole):
    def neg(action, test):
        return contrasts[f"{size}{action}"][test]["negative"]["passed"]

    transfer = all(neg(k, "peer") for k in ("put", "omit"))
    return {
        "transfer": transfer,
        "weight": transfer and neg("block", "peer"),
        "majority": bool(
            transfer and whole < 0 and neg("put", "half") and neg("omit", "half")
        ),
        "active": all(neg(k, "active") for k in p.ACTIONS),
    }


def gaps(scores):
    return {k: y[:, 0] - y[:, 1] for k, y in scores.items()}


def recovery(scores):
    """Descriptive overlap only. Never use recovery counts for ranking or decisions."""

    def hits(k):
        y = scores[k]
        return (y[:, 0] == y[:, 4]) & (y[:, 4] > y[:, 5])

    base, swap = hits("native"), hits("whole")
    lost = base & ~swap
    out = {}
    for size in p.SIZES:
        for peer in ("", "Peer"):
            put, omit, cut = [hits(f"{size}{a}{peer}") for a in p.ACTIONS]
            out[str(size) + peer] = {
                "lost": int(lost.sum()),
                "recovered": int((lost & omit).sum()),
                "newLoss": int((base & swap & ~omit).sum()),
                "sameLoss": int((lost & ~put).sum()),
                "both": int((lost & ~put & omit).sum()),
                "cutLoss": int((lost & ~cut).sum()),
            }
    return out


def describe(scores, ok, geo):
    g = gaps(scores)
    diag = {k: y[:, 6] - y[:, 7] for k, y in scores.items()}
    delta = {"whole": g["whole"] - g["native"]}
    out = {"whole": float(delta["whole"].mean()), "events": {}, "contrasts": {}}
    for k, y in scores.items():
        out["events"][k] = old.transitions(scores["native"], y)
    out["recovery"] = recovery(scores)
    for key, v in out["recovery"].items():
        k = key[0] + "omit" + key[1:]
        check(
            v["lost"] - v["recovered"] + v["newLoss"] == out["events"][k]["lost"],
            "paired recovery",
        )
    for size in p.SIZES:
        for act in p.ACTIONS:
            k = f"{size}{act}"
            rec = contrast(g, k, act, ok, geo[k])
            rec["diagnostic"] = float(effect(diag, k, act).mean())
            out["contrasts"][k] = rec
            delta[k] = effect(g, k, act)
            delta[k + "Peer"] = effect(g, k + "Peer", act)
    out["verdict"] = {
        str(size): decision(out["contrasts"], size, out["whole"]) for size in p.SIZES
    }
    return out, delta


def cell(jobs, i, z, order):
    def scores(j, read, k):
        return interleave([job[j][read][k] for job in jobs], z)

    base = scores(i, "live", "native")
    valid = audit.original(base, i, z)
    ok = valid["ok"] and old.prev.prior.eligible(
        old.metrics(scores(i ^ 1, "live", "native"))
    )
    b, c, w, q = p.indices(i)
    rows = [job[i] for job in jobs]
    align = np.array([r["alignment"][z] for r in rows]).sum(0)
    coeff = align[:16] / align[16]
    geo = audit.geometry(rows, z)
    row = {
        "row": i,
        "placement": z,
        "block": b + 1,
        "context": c,
        "word": p.LABELS[w],
        "code": p.CODES[c][z],
        "cue": ("first", "last")[q],
        "original": valid,
        "eligible": ok,
        "geometry": geo,
        "alignment": coeff.tolist(),
        "shares": {str(k): float(coeff[order[:k]].sum()) for k in p.SIZES},
    }
    deltas = {}
    for read in p.READS:
        grid = {k: scores(i, read, k) for k in p.NAMES}
        row[read], deltas[read] = describe(grid, ok, geo)
    return row, deltas


def weights():
    rng = np.random.default_rng(p.SEED)
    return (
        np.hstack(
            [rng.multinomial(96, np.full(96, 1 / 96), size=p.DRAWS) for _ in range(2)]
        )
        / 192
    )


def summarize(panel, w):
    n = len(panel)
    checkpoint = n // 2
    check(
        n in (16, 32)
        and [v[0]["block"] for v in panel] == [1] * checkpoint + [2] * checkpoint,
        "panel",
    )
    rows = [x[0] for x in panel]
    agg = {"n": n, "eligible": sum(y["eligible"] for y in rows)}
    agg["shares"] = {
        str(k): float(np.mean([r["shares"][str(k)] for r in rows])) for k in p.SIZES
    }
    pairs = {}
    for read in p.READS:
        rec = [row[read] for row in rows]
        votes = {}
        for size in map(str, p.SIZES):
            votes[size] = {
                k: sum(v["verdict"][size][k] for v in rec)
                for k in rec[0]["verdict"][size]
            }
        totals = {
            k: {
                field: sum(v["events"][k][field] for v in rec)
                for field in ("wins", "lost", "gained", "ties")
            }
            for k in p.NAMES
        }
        counts = {
            k: {
                test: {
                    s: sum(v["contrasts"][k][test][s]["passed"] for v in rec)
                    for s in ("negative", "positive")
                }
                for test in p.TESTS
            }
            for k in audit.KEYS
        }
        paired = {
            k: {field: sum(v["recovery"][k][field] for v in rec) for field in fields}
            for k, fields in rec[0]["recovery"].items()
        }
        agg[read] = {
            "counts": counts,
            "events": totals,
            "verdict": votes,
            "recovery": paired,
        }
        for k in panel[0][1][read]:
            pairs[read + "." + k] = np.hstack(
                [
                    np.mean([x[1][read][k] for x in cells], 0)
                    for cells in (panel[:checkpoint], panel[checkpoint:])
                ]
            )
    for k in ("whole", *audit.KEYS):
        pairs["mlp." + k] = pairs["live." + k] - pairs["fixed." + k]
    vals = np.column_stack(list(pairs.values()))
    check(vals.shape == (192, len(pairs)) and np.isfinite(vals).all(), "paired stems")
    agg["ci"] = dict(zip(pairs, old.interval(w, vals).tolist(), strict=True))
    return agg


def run(root=p.ROOT):
    jobs, doc = audit.load(root)
    cells = [
        cell(jobs, i, z, doc["selection"]["order"])
        for i in range(p.HOLDOUT)
        for z in (0, 1)
    ]
    w = weights()
    doc["rows"] = [x[0] for x in cells]
    doc["summary"] = [
        {
            name: summarize(
                [
                    x
                    for x in cells
                    if x[0]["context"] == ctx and p.indices(x[0]["row"])[2] in which
                ],
                w,
            )
            for name, which in SCOPES.items()
        }
        for ctx in range(3)
    ]
    count = sum(
        len(c[test])
        for row in doc["rows"]
        for r in p.READS
        for c in row[r]["contrasts"].values()
        for test in p.TESTS
    )
    check(count == p.TAILS, "family")
    return doc


if __name__ == "__main__":
    doc = old.stable(run())
    full.atomic(
        p.ROOT / "pivot-tributary.json",
        json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n",
    )
    print("ranking", doc["selection"]["order"])
    for scope, v in doc["summary"][0].items():
        print(
            scope,
            v["eligible"],
            "live",
            v["live"]["verdict"],
            "fixed",
            v["fixed"]["verdict"],
        )
