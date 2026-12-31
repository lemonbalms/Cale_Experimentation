"""Verify every product subset, upstream operand and equal-length control."""

import json
from functools import reduce

import numpy as np

from experiments.cale import pivot_cress_report as prior
from experiments.cale import pivot_hyssop as p
from experiments.cale import pivot_mixer as mixer
from experiments.cale.causal_stats import check
from experiments.cale.pivot_cress_breakdown import transitions
from experiments.cale.pivot_lovage_report import B_ROW, metrics, rank, strata, transfer

old, parent = prior.old, prior.parent
TOKENS = [
    "b06f6e355537b1ec883c3b03ff7559caafdac4787332e98d0d0e1edada54c3fb",
    "8094c8066b297dd4364b7f29cfcd764ffa2044ffa187d233d5ac4185ef46fdf2",
    "a754ea60e088d795d32da794b7d59e46e90f12500b4c20960375a06b579011cb",
]


def verify(row, i, j):
    n = parent.prior.numbers
    check(
        len(row["calls"]) == 8
        and all(tuple(a) in ((64, 0), (1, 0), (0, 1)) for a in row["calls"]),
        "tail passes",
    )
    check(set(row["arms"]) == set(p.ARMS) and len(row["geo"]) == 2, "arms")
    check(
        set(row["up_geo"]) == set("123456") and set(row["alpha"]) == set("1234567"),
        "sources",
    )
    for k in "1234567":
        group = row["geo"] if k == "7" else row["up_geo"][k]
        check(len(group) == 2, "paired sources")
        alpha = n(row["alpha"][k], (64,))
        for z, geo in enumerate(group):
            check(np.isclose(geo["energy"][1], np.square(alpha[z::2]).sum()), "alpha")
            geometry(geo, n)
    check(set(row["match"]) == set(p.MATCH), "matched controls")
    for c in row["match"].values():
        check((n(c["norms"], (64, 3)) >= 0).all(), "probe lengths")
    verify_scores(row, i, j, n)


def geometry(geo, n):
    gram = n(geo["gram"], (5, 5))
    e = n(geo["energy"], (5,))
    check(
        (e >= 0).all()
        and e[1] <= e[0] + 1e-8
        and np.isclose(gram[0, 0], e[3])
        and e[4] <= e[3] + 1e-8,
        "energy",
    )


def verify_scores(row, i, j, n):
    target = np.array(
        [ord(w[p.position(i)]) - 33 for pair in p.words(i)[j::3] for w in pair]
    )
    rival = np.array([ord(c) - 33 for pair in p.rival(i)[j::3] for c in pair])
    base = n(row["baseline"], (64, 8))
    times = n(row["second_count"], (64,))
    frozen = np.where(base[:, 4] == target, base[:, 5], base[:, 4])
    check(
        (frozen != target).all()
        and np.array_equal(
            base[:, 2], np.where(base[:, 4] == target, base[:, 7], base[:, 6])
        ),
        "frozen",
    )
    check(
        (times % 1 == 0).all()
        and (times >= 1).all()
        and (times[base[:, 6] == base[:, 7]] >= 2).all(),
        "multiplicity",
    )
    ids = np.stack([target, rival, frozen, np.full(64, 33)], 1)
    scores = [base]
    for arm in row["arms"].values():
        grid = arm["scores"]
        check(set(grid) == set(p.SCORES), "grid")
        scores.extend(grid.values())
    for c in row["match"].values():
        check(len(c["scores"]) == 2, "two signs")
        scores.extend(c["scores"])
    data = n(scores, (194, 64, 8))
    check(
        (data[..., 6] >= data[..., 7]).all()
        and (data[..., 4] != data[..., 5]).all()
        and (data[..., 4:6] % 1 == 0).all()
        and (data[..., 4:6] >= 0).all(),
        "ranks",
    )
    for k in range(4):
        for other_col in range(k):
            same = ids[:, k] == ids[:, other_col]
            check(
                np.array_equal(data[:, same, k], data[:, same, other_col]), "same token"
            )
        for idx in (4, 5):
            hit = ids[:, k] == data[..., idx]
            check(
                np.array_equal(data[..., k][hit], data[..., idx + 2][hit]),
                "rank identity",
            )
        other = ids[:, k] != data[..., 4]
        check((data[..., k][other] <= data[..., 7][other]).all(), "score ceiling")


def load(root):
    hashes = {}

    def read(name):
        return parent.prior.read(root, name, hashes)

    spec = read("pivot-hyssop-inputs.json")
    prev = read("pivot-lovage.json")
    check(
        spec == p.spec()
        and prev["spec"] == p.old.spec()
        and prev["tails"] == p.old.TAILS,
        "design",
    )
    jobs = []
    for j in range(3):
        name = f"pivot-609/prefix-{j}.json"
        ref = read(name)
        name2 = f"pivot-613/prefix-{j}.json"
        t = read(name2)
        trace = read(f"pivot-613/trace-{j}.json")
        check(
            trace["job"] == j
            and trace["mixer"] == mixer.WEIGHTS
            and trace["vocabulary"] == B_ROW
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


def length_gate(lengths):
    check(
        lengths.shape == (3, 32, 3)
        and (lengths >= 0).all()
        and np.isfinite(lengths).all(),
        "lengths",
    )
    u = lengths[:, :, :1]
    v = lengths[:, :, 1:]
    supported = bool(np.all((u == 0) | (v > 0)))
    power = np.linalg.norm(lengths, axis=1)
    ratios = power[:, 1:] / np.where(power[:, :1] > 0, power[:, :1], 1)
    good = ((v >= 0.95 * u) & (v <= 1.05 * u)).sum((0, 1))
    return {
        "low": float(ratios.min()),
        "high": float(ratios.max()),
        "good": good.tolist(),
        "supported": supported,
        "matched": bool(
            supported
            and np.all(good >= 92)
            and ratios.min() >= 0.95
            and ratios.max() <= 1.05
        ),
    }


def source_geometry(grams):
    if any(g[0][0] <= 0 for g in grams):
        return {fam: {"matched": False} for fam in p.FAMILIES}
    return prior.prior.direct_geometry(grams)


def collect(jobs, i, z):
    rows = [job[i] for job in jobs]

    def fetch(*keys):
        def read(r):
            for k in keys:
                r = r[k]
            return r

        a = np.asarray([read(r) for r in rows])
        return prior.prior.interleave(a.reshape(3, 64, -1), z)

    y = fetch("baseline")
    base = metrics(y)
    opposite = metrics(
        prior.prior.interleave([job[i ^ 1]["baseline"] for job in jobs], z),
    )
    qualified = prior.prior.eligible(base)
    paired = qualified and prior.prior.eligible(opposite)
    geo = [r["geo"][z] for r in rows]
    geom = prior.prior.direct_geometry([r["gram"] for r in geo])
    frame = {
        "wins": base[:, 3].reshape(4, 24).sum(1).astype(int).tolist(),
        "ties": int((y[:, 6] == y[:, 7]).sum()),
        "qualified": qualified,
        "paired": paired,
        "geometry": {k: geom[k] for k in p.FAMILIES},
        "energy": np.sum([r["energy"] for r in geo], 0).tolist(),
    }

    def stack(*keys):
        return np.stack([fetch("arms", arm, *keys) for arm in p.ARMS], 1)

    states = {"p0": np.repeat(y[:, None], 5, axis=1)}
    for key in p.SCORES:
        states[key] = stack("scores", key)
    scores = {k: metrics(v) for k, v in states.items()}
    frame["matrix"] = {
        k: transitions(rank(y), rank(v[:, 0])).tolist() for k, v in states.items()
    }
    frame["upstream"] = {
        k: source_geometry([r["up_geo"][k][z]["gram"] for r in rows]) for k in "123456"
    }
    frame["alpha"] = {k: fetch("alpha", k).mean().item() for k in "1234567"}
    count = fetch("second_count")[:, 0]
    frame["strata"] = {k: strata(y, states[k][:, 0], count) for k in ("d7", "d0", "p7")}
    frame["delta"] = {k: (v[:, 0] - base).mean(0).tolist() for k, v in scores.items()}
    frame["levels"] = {k: v[:, 0, :4].mean(0).tolist() for k, v in states.items()}
    frame["means"] = {}
    flags, items = {}, {}
    raw = {key: scores[a] - scores[b] for key, (a, b) in p.PAIRS.items()}
    raw.update(
        {
            key: scores[a] - scores[b] - scores[c] + scores[d]
            for key, (a, b, c, d) in p.COMBOS.items()
        }
    )
    for name, d in raw.items():
        frame["means"][name] = d[:, 0].mean(0).tolist()
        for family, idx in p.FAMILIES.items():
            tag = f"{z}_{family}"
            paths = p.PAIRS.get(name, ())
            for k in paths:
                if k.startswith("u"):
                    tag += "_" + k
            flags[tag] = (
                paired
                and geom[family]["matched"]
                and all(
                    frame["upstream"][k[1:]][family]["matched"]
                    for k in paths
                    if k.startswith("u")
                )
            )
            for h, field in enumerate(p.FIELDS):
                items[tag + "." + name + "." + field] = d[:, idx, h]
    frame["match"] = {}
    for op in p.MATCH:
        info = length_gate(np.asarray([r["match"][op]["norms"][z::2] for r in rows]))
        ref = scores[op[0] + ("0" if op.endswith("Only") else "7")][:, 0]
        ctrl = np.stack(
            [metrics(fetch("match", op, "scores", k)) - ref for k in range(2)], 1
        )
        if op.endswith("Need"):
            ctrl = -ctrl
        info["means"] = ctrl.mean(0).tolist()
        frame["match"][op] = info
        tag = f"{z}_length_{op}"
        flags[tag] = paired and info["matched"]
        joint = raw[op + "14"][:, :1]
        three = np.concatenate((joint, ctrl), 1)
        for h, field in enumerate(p.FIELDS):
            items[tag + "." + op + "14." + field] = three[:, :, h]
    return frame, flags, items


def decide(words, rows):
    grouped = {}
    for key, v in words.items():
        label = key.split(".", 1)[1]
        grouped.setdefault(label, []).append(v)
    out = {}
    for key, vs in grouped.items():
        check(
            len(vs) == (6 if key.split(".")[0] in [k + "14" for k in p.MATCH] else 4),
            "comparison coverage",
        )
        out[key] = vs[0] if len(set(vs)) == 1 else 0
    neg = all(out[k + ".gap"] == -1 for k in ("total", "pA", "dA"))

    def support(field):
        return [
            name
            for name in p.STREAMS
            if all(out[k + name + "." + field] == -1 for k in p.MATCH)
        ]

    def sizes(name):
        return [
            (r["means"][k + name][0], r["means"][k[0] + "A"][0])
            for r in rows
            for k in p.MATCH
        ]

    gap = support("gap")
    majority = [
        name
        for name in gap
        if neg and all(ref < 0 and v <= ref * 0.5 for v, ref in sizes(name))
    ]
    covered = [
        name
        for name in majority
        if all(abs(v - ref) <= 0.15 * abs(ref) for v, ref in sizes(name))
    ]
    sources = [
        k for k in p.BITS if all(out[op + k + ".gap"] == -1 for op in ("put", "drop"))
    ]
    strong = [
        k
        for k in sources
        if out["pA.gap"] == -1
        and all(
            r["means"]["pA"][0] < 0 and r["means"][op + k][0] <= r["means"]["pA"][0] / 2
            for op in ("put", "drop")
            for r in rows
        )
    ]
    small = [
        pair
        for pair in ("14", "23")
        if neg
        and all(
            abs(r["means"][k][0]) <= 0.1 * abs(r["means"][k[0] + "A"][0])
            for k in p.COMBOS
            if k.endswith(pair)
            for r in rows
        )
    ]
    return {
        "votes": out,
        "negative": neg,
        "gap": gap,
        "frozen": support("frozen"),
        "margin": support("margin"),
        "majority": majority,
        "covered": covered,
        "small": small,
        "sources": sources,
        "strong": strong,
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
        "transfer": transfer(frames),
        "trials": trials,
        "panels": panels,
        "words": words,
        "passing": passing,
        "tails": tails,
    }


if __name__ == "__main__":
    print(json.dumps(main(), separators=(",", ":"), allow_nan=False))
