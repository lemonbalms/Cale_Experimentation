"""Paired transfer, sign, control, restoration and native-error audits for one row."""

import json
from functools import reduce

import numpy as np

from experiments.cale import pivot_caraway_report as prior
from experiments.cale import pivot_cassia as p
from experiments.cale.causal_stats import check

old, parent = prior.old, prior.parent
TOKENS = [
    "21f4c0ca43c8e3b3ec4562ce6e0c07774f5b01c70eab883ed2f340d41535a9ee",
    "26b3eb36ae6f1fa355a66d2797c3fb6d6b7b41048038359b55d7a50aa579535c",
    "7edf2461008060b58fd1cc709a1071087868e3733ad2fff6998fdb0a1f81f233",
]


def truth(i):
    return np.array([[ord(w[p.position(i)]) - 33 for w in row] for row in p.words(i)])


def verify(row, t, other, i, j):
    n = parent.prior.numbers
    check(
        [x[:9] for x in row["baseline"]] == t["baseline"]
        and len(t["calls"]) == 9
        and all(tuple(x) in ((64, 0), (1, 0), (0, 1)) for x in t["calls"]),
        "baseline",
    )
    n(t["geometry"], (2, 2, 3, 3))
    for key in ("up", "gate", "prediction"):
        n(row[key], (64,))
    check(
        set(row["prediction"]) <= {-1, 0, 1}
        and set(row["arms"]) == set(p.MOVES)
        and set(row["paths"]) == set(p.PATHS),
        "layout",
    )
    scores = [row["baseline"]]
    for name in p.MOVES:
        n(row["gram"][name], (2, 5, 5))
        check(len(row["arms"][name]) == (5 if name == "cut" else 6), "arm count")
        scores.extend(row["arms"][name])
    for k in p.EDGES:
        n(t["paths"][k]["gram"], (2, 3, 3))
        for key in (k, "need" + k):
            q = row["paths"][key]
            check(len(q["lhs"]) == len(q["rhs"]) == 4, "contrasts")
            if key == k:
                check(q["rhs"] == [row["baseline"]] * 4, "isolated write")
                delta = n(t["paths"][k]["up"], (4, 64)) - np.array(row["up"])
            else:
                check(
                    q["lhs"] == [row["arms"]["up"][0]] * 3 + [row["arms"]["up"][5]],
                    "complete donor",
                )
                delta = np.array(other[0]["up"]) - n(
                    other[1]["paths"][k]["up"], (4, 64)
                )
                delta[3] = delta[3, np.arange(64) ^ 1]
            check(np.array_equal(q["delta"], delta), "write sign")
            scores.extend(q["lhs"] + q["rhs"])
    y = n(scores, (72, 64, 10))
    target = truth(i)[j::3].ravel()
    alt = np.where(target == 33, truth(i ^ 1)[j::3].ravel(), target)
    parent.check_scores(y[..., :9], target)
    parent.check_scores(y[..., [0, 1, 2, 3, 9, 5, 6, 7, 8]], alt)
    check(
        np.array_equal(np.where(target == 33, y[..., 1], y[..., 9]), y[..., 4]),
        "paired letter",
    )


def load(root):
    hashes = {}

    def read(k):
        return parent.prior.read(root, k, hashes)

    spec = read("pivot-cassia-inputs.json")
    prev = read("pivot-caraway.json")
    check(
        spec == p.spec()
        and prev["spec"] == p.old.spec()
        and prev["tails"] == p.old.TAILS,
        "previous",
    )
    seals = set()
    jobs, traces = [], []
    for j in range(3):
        refname = f"pivot-589/trace-{j}.json"
        ref = read(refname)
        prevname = f"pivot-589/caraway-{j}.json"
        base = read(prevname)
        name = f"pivot-593/trace-{j}.json"
        trace = read(name)
        v = read(f"pivot-593/cassia-{j}.json")
        check(
            all(prev["hashes"][s] == hashes[s] for s in [refname, prevname])
            and trace["spec"] == spec
            and trace["tokens"] == TOKENS[j]
            and trace["job"] == v["job"] == j
            and v["trace"] == hashes[name]
            and v["reader"] == p.READER
            and v["weights"] == base["weights"]
            and v["prior"] == base["prior"],
            "sealed jobs",
        )
        check(
            all(trace[k] == ref[k] for k in ["weights", "source", "prior", "blocks"])
            and len(trace["rows"]) == len(v["rows"]) == 24
            and trace["permutation_layers"] == 40
            and trace["undo_layers"] == 2
            and len(trace["fold"]) == 38
            and all(
                a == 48 and 0 <= c <= 48 and 174 - 64 * c <= b <= 174
                for a, b, c in trace["fold"]
            ),
            "checkpoint and execution",
        )
        for i, (q, t) in enumerate(zip(v["rows"], trace["rows"], strict=True)):
            check(len(bytes.fromhex(t["sealed"])) == 32, "state")
            seals.add(t["sealed"])
            verify(q, t, (v["rows"][i ^ 1], trace["rows"][i ^ 1]), i, j)
        jobs.append(v["rows"])
        traces.append(trace["rows"])
    check(len(seals) == 72, "unique")
    return traces, jobs, hashes


def interleave(rows, z):
    a = np.asarray(rows)
    check(a.shape[0] == 3 and a.shape[-2] == 64, "layout")
    return np.moveaxis(a[..., z::2, :], -2, 0).reshape(96, *a.shape[1:-2], a.shape[-1])


def metrics(y, answer):
    sign = 1 if answer else -1
    chosen = y[..., 1 if answer else 9]
    hit = (y[..., 5] == 33) if answer else y[..., 5] != 33
    # The correct non-B letter may also be outranked by a third token.
    margin = chosen - np.where(hit & (chosen == y[..., 7]), y[..., 8], y[..., 7])
    return np.stack(
        [
            y[..., 1] * sign,
            (y[..., 1] - y[..., 9]) * sign,
            margin,
            (margin > 0).astype(float),
        ],
        -1,
    )


def eligible(w):
    m = w[:, 2].reshape(4, 24)
    wins = (m > 0).sum(1)
    return bool(wins.sum() >= 80 and wins.min() >= 17 and m.mean(1).min() > 0)


def classify(y, pred, is_b):
    certain = y[:, 7] > y[:, 8]
    top = y[:, 5] == 33
    wrong = certain & (top != is_b)
    target = 1 if is_b else -1
    correct = pred == target
    hits = correct.reshape(4, 24).sum(1)
    return {
        "hits": hits.tolist(),
        "passed": bool(hits.sum() >= 87 and hits.min() >= 21),
        "err": int(wrong.sum()),
        "follow": int((wrong & correct).sum()),
        "top": int((wrong & (pred == -target)).sum()),
        "ties": int((~certain).sum()),
        "abstain": int((pred == 0).sum()),
    }


def direct_geometry(grams):
    g = np.asarray(grams)
    rot = parent.geometry(g[:, :3, :3])
    check(
        np.allclose(g, g.transpose(0, 2, 1)) and np.linalg.eigvalsh(g).min() >= -1e-8,
        "output gram",
    )
    powers = np.diagonal(g, axis1=1, axis2=2)
    peer = {"matched": False}
    if (powers[:, [0, 3, 4]] > 0).all():
        ratio = np.sqrt(powers[:, 3:] / powers[:, :1])
        peer = {
            "low": float(ratio.min()),
            "high": float(ratio.max()),
            "matched": bool(ratio.min() >= 0.95 and ratio.max() <= 1.05),
        }
    return {"rotate": rot, "peer": peer, "same": rot}


def collect(jobs, traces, i, z):
    is_b = z == i % 2

    def fetch(index, z, *keys):
        def at(job):
            v = job[index]
            for k in keys:
                v = v[k]
            return v

        return interleave([at(j) for j in jobs], z)

    y = fetch(i, z, "baseline")
    base = metrics(y, is_b)
    ok = eligible(base)
    paired = (
        ok
        and eligible(metrics(fetch(i ^ 1, z, "baseline"), not is_b))
        and eligible(metrics(fetch(i ^ 1, z ^ 1, "baseline"), is_b))
    )
    pred = np.array([j[i]["prediction"][z::2] for j in jobs]).T.ravel()
    u = parent.geometry([j[ii]["geometry"] for j in traces for ii in (i, i ^ 1)])
    frame = {
        "wins": base[:, 3].reshape(4, 24).sum(1).astype(int).tolist(),
        "qualified": ok,
        "paired": paired,
        "reader": classify(y, pred, is_b),
        "gates": {},
        "moves": {},
        "geometry": {},
        "U": u,
    }
    effects = {}
    for k in (*p.MOVES, *p.PATHS):
        if k in p.MOVES:
            geo = direct_geometry([j[i]["gram"][k][z] for j in jobs])
            after = metrics(fetch(i, z, "arms", k), is_b)
            diff = after - base[:, None]
            frame["moves"][k] = np.stack(
                [(diff[..., 3] < 0).sum(0), (diff[..., 3] > 0).sum(0)], 1
            ).tolist()
            families = p.FAMILIES
            names = p.FIELDS
        else:
            ii = i ^ 1 if k.startswith("need") else i
            rot = parent.geometry([j[ii]["paths"][k[-1]]["gram"][z] for j in traces])
            geo = {"rotate": rot, "same": rot}
            v = [metrics(fetch(i, z, "paths", k, f), is_b) for f in ("lhs", "rhs")]
            scalar = np.asarray([j[i]["paths"][k]["delta"] for j in jobs])
            up = interleave(scalar[..., None], z) * (-1 if is_b else 1)
            diff = np.concatenate([v[0] - v[1], up], 2)
            families = p.ROUTES
            names = (*p.FIELDS, "scalar")
        frame["geometry"][k] = geo
        for fam, ix in families.items():
            if fam == "same" and k == "cut":
                continue
            tag = f"{z}_{k}_{fam}"
            frame["gates"][tag] = (ok if k == "cut" else paired) and geo[fam]["matched"]
            for l, col in enumerate(names):
                effects[tag + "." + col] = diff[:, ix, l]
    return frame, effects


def verdict(words, k, field):
    groups = p.FAMILIES if k in p.MOVES else p.ROUTES
    votes = {
        words[f"{z}_{k}_{fam}.{field}"]
        for z in range(2)
        for fam in groups
        if k != "cut" or fam != "same"
    }
    return votes.pop() if len(votes) == 1 else 0


def main(root=p.ROOT):
    traces, jobs, hashes = load(root)
    check(old.p.FAMILY == p.FAMILY, "threshold")
    weights = old.draws(p.SEED)
    frames, trials, panels, words, passing = {}, {}, {}, {}, {}
    for i in range(24):
        panel, c, w, h = p.indices(i)
        key = f"{panel + 1}.{p.CONTEXTS[c]}.{p.LABELS[w]}.{h}"
        fr, data, gates = {}, {}, {}
        for z in range(2):
            row, values = collect(jobs, traces, i, z)
            fr[str(z)] = row
            data.update(values)
            gates.update(row["gates"])
        frames[key] = fr
        trials[key] = old.test_effects(data, gates, weights)
    for c in p.CONTEXTS:
        for w in p.LABELS:
            for h in range(2):
                key = f"{c}.{w}.{h}"
                panels[key] = old.agree(
                    *(trials[f"{j}." + key]["verdict"] for j in (1, 2))
                )
        words[c] = reduce(
            old.agree, (v for k, v in panels.items() if k.split(".")[0] == c)
        )
        passing[c] = {
            k: {
                field: verdict(words[c], k, field)
                for field in (p.FIELDS if k in p.MOVES else (*p.FIELDS, "scalar"))
            }
            for k in (*p.MOVES, *p.PATHS)
        }
        passing[c]["reader"] = all(
            row["reader"]["passed"]
            for k, v in frames.items()
            if k.split(".")[1] == c
            for row in v.values()
        )
    tails = sum(len(t["labels"]) * 6 for t in trials.values())
    check(tails == p.TAILS <= p.FAMILY, "test coverage")
    return {
        "spec": p.spec(),
        "hashes": hashes,
        "frames": frames,
        "trials": trials,
        "panels": panels,
        "words": words,
        "passing": passing,
        "tails": tails,
    }


if __name__ == "__main__":
    print(json.dumps(main(), separators=(",", ":"), allow_nan=False))
