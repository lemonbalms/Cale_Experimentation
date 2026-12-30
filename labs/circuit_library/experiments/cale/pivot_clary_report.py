"""Test the four residual writes and changes caused by downstream recomputation."""

import json
from functools import reduce

import numpy as np

from experiments.cale import pivot_clary as p
from experiments.cale import pivot_cress_report as prior
from experiments.cale.causal_stats import check
from experiments.cale.pivot_cress_breakdown import transitions

old, parent = prior.old, prior.parent
TOKENS = [
    "009c72dda6219725c20e96ea013fff20813ccc9547f0bbedd7a1d05200cbf6ad",
    "e120b8e03d3583e2f8aefbee2e2a93a9e3a7e53c6d2e0c38710acc75dab4f3d9",
    "75d559ba551546abb940d7e75241089fa5e481ea1a136f996e254dff7aa40aea",
]


def verify(row, i, j):
    n = parent.prior.numbers
    check(
        len(row["calls"]) == 8
        and row["propagated"] == 40
        and all(tuple(a) in ((64, 0), (1, 0), (0, 1)) for a in row["calls"]),
        "tail passes",
    )
    check(set(row["arms"]) == set(p.ARMS) and len(row["geo"]) == 2, "arms")
    for geo in row["geo"]:
        gram = n(geo["gram"], (5, 5))
        e = n(geo["energy"], (5,))
        check(
            (e >= 0).all()
            and e[1] <= e[0] + 1e-8
            and np.isclose(gram[0, 0], e[3])
            and e[4] <= e[3] + 1e-8,
            "energy",
        )
    scores = [row["baseline"]]
    for arm in row["arms"].values():
        check(set(arm["scores"]) == set(p.SCORES), "grid")
        for d in ("38", "39"):
            route = arm["r" + d]
            swap, order = n([route["swap"], route["order"]], (2, 64))
            check(
                set(swap) <= {0, 1}
                and set(order) <= {0, 1}
                and not (swap * order).any(),
                "routes",
            )
            mask = swap == 0
            check(
                np.array_equal(
                    np.asarray(arm["scores"][d + "set"])[mask],
                    np.asarray(arm["scores"]["1111"])[mask],
                ),
                "stable selection",
            )
        scores.extend(arm["scores"].values())
    y = n(scores, (126, 64, 13))
    x = np.array([[ord(c) - 33 for c in w] for pair in p.words(i)[j::3] for w in pair])
    target = x[:, p.position(i)]
    rival = np.array([ord(w) - 33 for pair in p.rival(i)[j::3] for w in pair])
    check(
        (target != rival).all() and not (x[None, :, :] == y[:, :, 8, None]).any(),
        "token identities",
    )
    check(
        np.array_equal(y[..., 11], y[..., :8].max(-1))
        and (y[..., 11] >= y[..., 12]).all()
        and (y[..., 9] != y[..., 10]).all()
        and (y[..., 8:11] % 1 == 0).all(),
        "top scores",
    )
    ids = np.column_stack([target, rival, np.full(64, 33), x[:, 1:5]])
    for k in range(7):
        for rank in (9, 10):
            mask = y[..., rank] == ids[:, k]
            check(
                np.array_equal(y[..., k][mask], y[..., rank + 2][mask]),
                "rank alignment",
            )
        mask = y[..., 9] != ids[:, k]
        check((y[..., k][mask] <= y[..., 12][mask]).all(), "second bound")
    for k in (0, 1):
        mask = ids[:, k] == 33
        check(np.array_equal(y[:, mask, k], y[:, mask, 2]), "B alignment")
    check(
        (y[..., 7][y[..., 9] != y[..., 8]] <= y[..., 12][y[..., 9] != y[..., 8]]).all(),
        "outside bound",
    )


def load(root):
    hashes = {}

    def read(name):
        return parent.prior.read(root, name, hashes)

    spec = read("pivot-clary-inputs.json")
    prev = read("pivot-mace.json")
    check(
        spec == p.spec()
        and prev["spec"] == p.old.spec()
        and prev["tails"] == p.old.TAILS,
        "design",
    )
    jobs = []
    for j in range(3):
        name = f"pivot-601/trace-{j}.json"
        ref = read(name)
        name2 = f"pivot-605/prefix-{j}.json"
        t = read(name2)
        trace = read(f"pivot-605/trace-{j}.json")
        check(
            trace["job"] == j
            and trace["prefix"] == hashes[name2]
            and trace["spec"] == spec
            and len(trace["rows"]) == 24
            and trace["undo_layers"] == trace["permutation_layers"] == 2
            and trace["weights"]
            and all(t["weights"][k] == v for k, v in trace["weights"].items()),
            "trace",
        )
        check(
            hashes[name] == prev["hashes"][name]
            and all(t[k] == ref[k] for k in ["weights", "source", "prior", "axis"])
            and t["axis"] == p.AXIS == prior.SEAL
            and t["tokens"] == TOKENS[j]
            and t["job"] == j
            and t["spec"] == spec,
            "seal",
        )
        check(
            len(t["rows"]) == 24
            and len(set(t["rows"])) == 24
            and all(len(k) == 64 for k in t["rows"])
            and t["permutation_layers"] == 38
            and t["undo_layers"] == 0
            and len(t["fold"]) == 38
            and all(
                a == 48 and 0 <= c <= 48 and 174 - 64 * c <= b <= 174
                for a, b, c in t["fold"]
            ),
            "coverage",
        )
        for i, row in enumerate(trace["rows"]):
            verify(row, i, j)
        jobs.append(trace["rows"])
    return jobs, hashes


def decompose(values):
    # Invert the subset sums of a 4-factor Boolean cube, keeping each pair intact.
    data = np.stack([values[k] for k in p.VERTICES])
    out = data.copy()
    for bit in (1, 2, 4, 8):
        for mask in range(16):
            if mask & bit:
                out[mask] -= out[mask ^ bit]
    check(np.array_equal(out.sum(0), data[-1]), "factorial closure")
    return {k: float(x.mean()) for k, x in zip(p.VERTICES, out, strict=True)}


def metrics(y, is_b):
    t = y[..., 0]
    margin = t - np.where(t == y[..., 11], y[..., 12], y[..., 11])
    return np.stack(
        [
            t - y[..., 1],
            t,
            t - y[..., 3:7].max(-1),
            t - y[..., 7],
            margin,
            margin > 0,
            y[..., 2] * (1 if is_b else -1),
        ],
        -1,
    )


def eligible(values):
    return prior.prior.eligible(values[:, [0, 1, 4, 5]])


def rank(y):
    return y[:, [0, 1, 2, 3, 0, 9, 10, 11, 12]]


def lost(x, y):
    # Count ties separately, including any tie among incorrect tokens.
    mask = (x[:, 0] == x[:, 11]) & (x[:, 11] > x[:, 12])
    strict = mask & (y[:, 11] > y[:, 12]) & (y[:, 0] < y[:, 11])
    inside = strict & (y[:, 3:7].max(1) == y[:, 11])
    outside = strict & (y[:, 7] == y[:, 11])
    rival = strict & ~inside & ~outside
    check((y[rival, 1] == y[rival, 11]).all(), "endpoint coverage")
    return [
        int(m.sum()) for m in (rival, inside, outside, mask & (y[:, 11] == y[:, 12]))
    ]


def collect(jobs, i, z):
    code = p.CODES[i // 4 % 3][z]
    is_b = code[i % 2] == "B"
    rows = [job[i] for job in jobs]

    def fetch(*keys):
        def read(r):
            for k in keys:
                r = r[k]
            return r

        a = np.asarray([read(r) for r in rows])
        return prior.prior.interleave(a.reshape(3, 64, -1), z)

    y = fetch("baseline")
    base = metrics(y, is_b)
    opposite = metrics(
        prior.prior.interleave([job[i ^ 1]["baseline"] for job in jobs], z),
        code[1 - i % 2] == "B",
    )
    qualified = eligible(base)
    paired = qualified and eligible(opposite)
    geo = [r["geo"][z] for r in rows]
    geom = prior.prior.direct_geometry([r["gram"] for r in geo])
    frame = {
        "wins": base[:, 5].reshape(4, 24).sum(1).astype(int).tolist(),
        "ties": int((y[:, 11] == y[:, 12]).sum()),
        "qualified": qualified,
        "paired": paired,
        "geometry": {k: geom[k] for k in p.FAMILIES},
        "energy": np.sum([r["energy"] for r in geo], 0).tolist(),
        "routes": {},
    }

    def stack(*keys):
        return np.stack([fetch("arms", arm, *keys) for arm in p.ARMS], 1)

    states = {"0000": np.repeat(y[:, None], 5, axis=1)}
    for key in p.SCORES:
        states[key] = stack("scores", key)
    scores = {k: metrics(v, is_b) for k, v in states.items()}
    frame["matrix"] = {
        k: transitions(rank(y), rank(v[:, 0])).tolist() for k, v in states.items()
    }
    for k in ("r38", "r39"):
        frame["routes"][k] = {
            mode: stack(k, mode)[:, :, 0].sum(0).astype(int).tolist()
            for mode in ("swap", "order")
        }
    frame["losses"] = {k: lost(y, v[:, 0]) for k, v in states.items()}
    frame["delta"] = {k: (v[:, 0] - base).mean(0).tolist() for k, v in scores.items()}
    frame["interaction"] = decompose({k: scores[k][:, 0, 0] for k in p.VERTICES})
    raw = {}
    frame["means"] = {}
    for op, (hi, lo) in p.PAIRS.items():
        d = scores[hi] - scores[lo]
        frame["means"][op] = d[:, 0].mean(0).tolist()
        for h, field in enumerate(p.FIELDS):
            raw[op + "." + field] = d[:, :, h]
    flags, items = {}, {}
    for family, idx in p.FAMILIES.items():
        tag = f"{z}_{family}"
        flags[tag] = paired and geom[family]["matched"]
        for name, x in raw.items():
            items[tag + "." + name] = x[:, idx]
    return frame, flags, items


def decide(words, rows):
    fields = {key.split(".", 1)[1] for key in words}
    out = {}
    for field in sorted(fields):
        votes = {words[f"{z}_{fam}." + field] for z in range(2) for fam in p.FAMILIES}
        out[field] = votes.pop() if len(votes) == 1 else 0

    negative = out["total.gap"] == -1
    direct = [k for k in p.BITS if out[f"put{k}.gap"] == out[f"need{k}.gap"] == -1]
    majority = [
        k
        for k in direct
        if negative
        and all(
            r["means"]["total"][0] < 0
            and 2 * r["means"][op + k][0] <= r["means"]["total"][0]
            for r in rows
            for op in ("put", "need")
        )
    ]
    flows = [k for k in "AMT" if out[f"flow{k}.gap"] == out[f"stop{k}.gap"] == -1]
    return {
        "votes": out,
        "negative": negative,
        "direct": direct,
        "majority": majority,
        "flows": flows,
    }


def main(root=p.ROOT):
    jobs, hashes = load(root)
    check(old.p.FAMILY == p.FAMILY, "threshold")
    weights = old.draws(p.SEED)
    frames, trials, panels, words, passing = {}, {}, {}, {}, {}
    for i in range(24):
        panel, c, w, h = p.indices(i)
        key = f"{panel + 1}.{p.CONTEXTS[c]}.{p.LABELS[w]}.{h}"
        fr, flags, items = {}, {}, {}
        for z in range(2):
            fr[str(z)], g, v = collect(jobs, i, z)
            flags.update(g)
            items.update(v)
        frames[key] = fr
        trials[key] = old.test_effects(items, flags, weights)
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
        passing[c] = decide(
            words[c],
            [
                row
                for k, r in frames.items()
                if k.split(".")[1] == c
                for row in r.values()
            ],
        )
    tails = sum(len(t["labels"]) * 6 for t in trials.values())
    check(tails == p.TAILS <= p.FAMILY, "tests")
    return {
        "hashes": hashes,
        "spec": p.spec(),
        "frames": frames,
        "trials": trials,
        "panels": panels,
        "words": words,
        "passing": passing,
        "tails": tails,
    }


if __name__ == "__main__":
    print(json.dumps(main(), separators=(",", ":"), allow_nan=False))
