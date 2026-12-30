"""Pair the residual isolation, removal and blind donor comparisons by stem."""

import json
from functools import reduce

import numpy as np

from experiments.cale import pivot_cassia_report as prior
from experiments.cale import pivot_cress as p
from experiments.cale.causal_stats import check
from experiments.cale.pivot_caraway_report import bf

old, parent = prior.old, prior.parent
TOKENS = [
    "5381b1b910aadc4e28fbf3691d4140dcd1f611879623d2813aab7e794914d0e4",
    "4c89825b7ce5b1ea3444aee9bb216f2370cb93d0db2a805a9b5f3f12da31b265",
    "7bc6ad7960bfc68f944261ec0fb0282aed06e783170bf93fa507c2e828c89b27",
]
SEAL = "e1301b7d43186155fe758b549f7bc09b034e12aeb45fcb81c11620aaad828d6a"


def truth(i):
    return np.array([[ord(w[p.position(i)]) - 33 for w in pair] for pair in p.words(i)])


def verify(row, t, other, i, j):
    n = parent.prior.numbers
    check(
        [x[:9] for x in row["baseline"]] == t["baseline"]
        and len(t["calls"]) == 9
        and all(tuple(x) in ((64, 0), (1, 0), (0, 1)) for x in t["calls"]),
        "baseline",
    )
    n(t["geometry"], (2, 2, 3, 3))
    for k in ("prediction", "gate", "up", "other"):
        n(row[k], (64,))
    check(
        set(row["prediction"]) <= {-1, 0, 1}
        and row["fixed"] == bf(-1.4957150512491353)
        and set(row["arms"]) == set(p.MOVES)
        and set(row["paths"]) == set(p.PATHS),
        "layout",
    )
    g, u, v, w = [np.array(r[k]) for r in [row, other[0]] for k in ["gate", "up"]]
    for k, x in zip(
        p.MOVES, (g * w, g * row["other"], g * row["fixed"], v * u, v * w), strict=True
    ):
        check(np.array_equal(row["products"][k], bf(x)), "native factor product")
    scores = [row["baseline"], row["full"], *row["arms"].values()]
    n(t["full"], (64,))
    for k in p.PATHS:
        scores.extend(row["paths"][k])
        n(t["paths"][k]["up"], (5, 64))
        for geometry in t["paths"][k]["geo"]:
            n(geometry["gram"], (5, 5))
            e = n(geometry["energy"], (5,))
            check(
                (e >= 0).all()
                and e[1] <= e[0] + 1e-8
                and np.isclose(e[3], geometry["gram"][0][0])
                and e[4] <= e[3] + 1e-8,
                "projection energy",
            )
    y = n(scores, (17, 64, 10))
    target = truth(i)[j::3].ravel()
    rival = np.array([ord(letter) - 33 for pair in p.rival(i)[j::3] for letter in pair])
    check((target != rival).all(), "different scored tokens")
    parent.check_scores(y[..., :9], target)
    parent.check_scores(y[..., [0, 1, 2, 3, 9, 5, 6, 7, 8]], rival)
    for tok, idx in ((target, 4), (rival, 9)):
        mask = tok == 33
        check(np.array_equal(y[:, mask, idx], y[:, mask, 1]), "B alignment")


def load(root):
    hashes = {}

    def read(k):
        return parent.prior.read(root, k, hashes)

    spec = read("pivot-cress-inputs.json")
    prev = read("pivot-cassia.json")
    check(
        spec == p.spec()
        and prev["spec"] == p.old.spec()
        and prev["tails"] == p.old.TAILS,
        "previous",
    )
    seals = set()
    jobs, traces = [], []
    banks = [[] for _ in range(4)]
    for j in range(3):
        refname = f"pivot-593/trace-{j}.json"
        ref = read(refname)
        prevname = f"pivot-593/cassia-{j}.json"
        base = read(prevname)
        for ix in (*range(4), *range(12, 16)):
            banks[ix % 4].extend(base["rows"][ix]["up"])
        name = f"pivot-597/trace-{j}.json"
        trace = read(name)
        v = read(f"pivot-597/cress-{j}.json")
        check(
            all(prev["hashes"][s] == hashes[s] for s in [refname, prevname])
            and trace["spec"] == spec
            and trace["tokens"] == TOKENS[j]
            and trace["job"] == v["job"] == j
            and v["trace"] == hashes[name]
            and v["axis"] == trace["axis"] == SEAL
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
    bank = np.array(banks)
    check(bank.shape == (4, 384), "prior donors")
    for j, job in enumerate(jobs):
        for i, q in enumerate(job):
            check(
                np.array_equal(q["other"], bank[i % 4, p.donors(i, j)]),
                "donor selection",
            )
    return traces, jobs, hashes


def metrics(y, is_b):
    delta = y[..., 4] - np.where(y[..., 4] == y[..., 7], y[..., 8], y[..., 7])
    return np.stack(
        [
            y[..., 1] * (1 if is_b else -1),
            y[..., 4] - y[..., 9],
            delta,
            (delta > 0).astype(float),
        ],
        -1,
    )


def cancellation(cells):
    du, dg, joint = cells
    return bool(abs(joint) < 0.5 * max(abs(du), abs(dg)))


def collect(jobs, traces, i, z):
    is_b = p.CODES[i // 4 % 3][z][i % 2] == "B"

    def fetch(rows, *path):
        def read(job):
            x = job[i]
            for k in path:
                x = x[k]
            return x

        return prior.interleave([read(job) for job in rows], z)

    def feature(jobs, i, key):
        return np.array([job[i][key][z::2] for job in jobs]).T.ravel()

    y = fetch(jobs, "baseline")
    base = metrics(y, is_b)
    match = prior.eligible(base)
    other = prior.interleave([job[i ^ 1]["baseline"] for job in jobs], z)
    paired = match and prior.eligible(
        metrics(other, p.CODES[i // 4 % 3][z][1 - i % 2] == "B")
    )
    pred = feature(jobs, i, "prediction")
    reader = prior.classify(y, pred, is_b)
    frame = {
        "wins": base[:, 3].reshape(4, 24).sum(1).astype(int).tolist(),
        "qualified": match,
        "paired": paired,
        "reader": reader,
        "moves": {},
        "gates": {},
        "geometry": {},
        "energy": {},
        "means": {},
    }
    effects = {}
    changes = []
    for k in p.MOVES:
        d = metrics(fetch(jobs, "arms", k), is_b) - base
        frame["moves"][k] = [int((d[:, 3] < 0).sum()), int((d[:, 3] > 0).sum())]
        frame["means"][k] = d.mean(0).tolist()
        changes.append(d)
    blind = np.stack(changes[:3], 1)
    frame["gates"][str(z) + "_direct"] = paired
    for l, field in enumerate(p.FIELDS):
        effects[f"{z}_direct." + field] = blind[:, :, l]
    g, u, v, w = [feature(jobs, h, k) for h in (i, i ^ 1) for k in ("gate", "up")]
    du, dg, cross = g * (w - u), u * (v - g), (v - g) * (w - u)
    check(np.array_equal(du + dg + cross, v * w - g * u), "interaction identity")
    prod = [float(x.mean()) for x in [du, dg, v * w - g * u]]
    logit = [frame["means"][k][0] * (1 if is_b else -1) for k in ["up", "gate", "both"]]
    frame["interaction"] = {
        "product": prod,
        "cross": float(cross.mean()),
        "logit": logit,
        "cancel": cancellation(prod) and cancellation(logit),
    }
    sign = -1 if is_b else 1
    total = metrics(fetch(jobs, "full"), is_b)
    full_u = feature(traces, i, "full")
    frame["means"]["full"] = [
        *(total - base).mean(0).tolist(),
        float((full_u - u).mean() * sign),
    ]
    for k in p.PATHS:
        entries = [j[i]["paths"][k]["geo"][z] for j in traces]
        geo = prior.direct_geometry([e["gram"] for e in entries])
        e = np.sum([r["energy"] for r in entries], 0)
        frame["geometry"][k] = {f: geo[f] for f in p.FAMILIES}
        frame["energy"][k] = e.tolist()
        raw = metrics(fetch(jobs, "paths", k), is_b)
        scalar = prior.interleave(
            np.asarray([t[i]["paths"][k]["up"] for t in traces])[..., None], z
        )[:, :, 0]
        diff = raw - base[:, None] if k == "part" else total[:, None] - raw
        ds = scalar - u[:, None] if k == "part" else full_u[:, None] - scalar
        values = np.concatenate([diff, sign * ds[:, :, None]], 2)
        frame["means"][k] = values[:, 0].mean(0).tolist()
        for fam, idx in p.FAMILIES.items():
            tag = f"{z}_{k}_{fam}"
            frame["gates"][tag] = paired and geo[fam]["matched"]
            for l, field in enumerate((*p.FIELDS, "scalar")):
                effects[tag + "." + field] = values[:, idx, l]
    return frame, effects, blind[:, :, 3]


def consensus(v, k, m):
    keys = (
        [f"{z}_direct.{m}" for z in range(2)]
        if k == "direct"
        else [f"{z}_{k}_{fam}.{m}" for z in range(2) for fam in p.FAMILIES]
    )
    votes = {v[tag] for tag in keys}
    return votes.pop() if len(votes) == 1 else 0


def majority(rows):
    return all(
        row["means"]["full"][f] > 0
        and row["means"][k][f] >= 0.5 * row["means"]["full"][f]
        for row in rows
        for k in p.PATHS
        for f in (1, 4)
    )


def main(root=p.ROOT):
    traces, jobs, hashes = load(root)
    check(old.p.FAMILY == p.FAMILY, "threshold")
    weights = old.draws(p.SEED)
    frames, trials, panels, words, passing = {}, {}, {}, {}, {}
    nets = np.zeros((2, 96, 3))
    for i in range(24):
        panel, c, w, h = p.indices(i)
        key = f"{panel + 1}.{p.CONTEXTS[c]}.{p.LABELS[w]}.{h}"
        fr, data, gates = {}, {}, {}
        for z in range(2):
            row, values, strict = collect(jobs, traces, i, z)
            fr[str(z)] = row
            data.update(values)
            gates.update(row["gates"])
            nets[panel] += strict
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
        summary = {
            k: {
                m: consensus(words[c], k, m)
                for m in (p.FIELDS if k == "direct" else (*p.FIELDS, "scalar"))
            }
            for k in ("direct", *p.PATHS)
        }
        rows = [
            r for k, g in frames.items() if k.split(".")[1] == c for r in g.values()
        ]
        summary["reader"] = all(r["reader"]["passed"] for r in rows)
        summary["cancel"] = all(r["interaction"]["cancel"] for r in rows)
        summary["path"] = c == "change" and all(
            summary[k][m] == 1 for k in p.PATHS for m in ("scalar", "gap")
        )
        summary["majority"] = summary["path"] and majority(rows)
        passing[c] = summary
    pooled = [old.test_effects({"all.strict": x}, {"all": True}, weights) for x in nets]
    by_code = {
        code: sum(
            q["moves"]["up"][1] - q["moves"]["up"][0]
            for k, rows in frames.items()
            if k.split(".")[1] == p.CONTEXTS[c]
            for q in [rows[str(z)]]
        )
        for c, codes in enumerate(p.CODES)
        for z, code in enumerate(codes)
    }
    general = (
        all(t["verdict"]["all.strict"] == 1 for t in pooled)
        and min(by_code.values()) >= 0
    )
    tails = sum(len(t["labels"]) * 6 for t in [*trials.values(), *pooled])
    check(tails == p.TAILS <= p.FAMILY, "coverage")
    return {
        "spec": p.spec(),
        "hashes": hashes,
        "frames": frames,
        "trials": trials,
        "panels": panels,
        "words": words,
        "passing": passing,
        "tails": tails,
        "pooled": pooled,
        "by_code": by_code,
        "general": general,
    }


if __name__ == "__main__":
    print(json.dumps(main(), separators=(",", ":"), allow_nan=False))
