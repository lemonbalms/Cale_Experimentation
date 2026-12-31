"""Paired readout tests with fixed original competitors and margin strata."""

import json
from functools import reduce

import numpy as np

from experiments.cale import pivot_cress_report as prior
from experiments.cale import pivot_lovage as p
from experiments.cale import pivot_mixer as mixer
from experiments.cale.causal_stats import check
from experiments.cale.pivot_cress_breakdown import transitions

old, parent = prior.old, prior.parent
TOKENS = [
    "cb0fb52e9df8aec76b2a668120334a3ab0ea751940622a25725ddefc53a061de",
    "2f7e62f4550c90182c4a77c07b1820801aeed19634c3112892e34bbfb1843440",
    "3b580a601580b90c5a28c79cb9b34b7f4251b0f2269f4d6cb29d533990536ceb",
]
B_ROW = "0b911974bfe69df17c54d0716c0a4a78c3bb6198cbbfc55135ecc6174ce92b54"


def verify(row, i, j):
    n = parent.prior.numbers
    check(
        len(row["calls"]) == 8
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
        for mode in "pd":
            a, b = (np.array(grid.get(mode + "0", base)), np.array(grid[mode + "7"]))
            v = n(arm["stats"][mode], (64, 4))
            check((v >= 0).all() and (v[:, 1] <= v[:, 0] + 1e-8).all(), "projection")
            for sign, left, right in [("+", a, b), ("-", b, a)]:
                check(
                    np.array_equal(
                        np.asarray(grid[mode + sign + "Brow"])[:, :4],
                        np.where(ids == 33, right[:, :4], left[:, :4]),
                    ),
                    "row intervention",
                )
    data = n(scores, (276, 64, 8))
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
        for rank in (4, 5):
            hit = ids[:, k] == data[..., rank]
            check(
                np.array_equal(data[..., k][hit], data[..., rank + 2][hit]),
                "rank identity",
            )
        other = ids[:, k] != data[..., 4]
        check((data[..., k][other] <= data[..., 7][other]).all(), "score ceiling")


def load(root):
    hashes = {}

    def read(name):
        return parent.prior.read(root, name, hashes)

    spec = read("pivot-lovage-inputs.json")
    prev = read("pivot-clary.json")
    check(
        spec == p.spec()
        and prev["spec"] == p.old.spec()
        and prev["tails"] == p.old.TAILS,
        "design",
    )
    jobs = []
    for j in range(3):
        name = f"pivot-605/prefix-{j}.json"
        ref = read(name)
        name2 = f"pivot-609/prefix-{j}.json"
        t = read(name2)
        trace = read(f"pivot-609/trace-{j}.json")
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


def metrics(y):
    t = y[..., 0]
    margin = t - np.where(t == y[..., 6], y[..., 7], y[..., 6])
    return np.stack([t - y[..., 1], t - y[..., 2], margin, margin > 0], -1)


def rank(y):
    return y[:, [0, 1, 2, 3, 0, 4, 5, 6, 7]]


def strata(y, after, count):
    hit = metrics(y)[:, 3] > 0
    now = metrics(after)[:, 3] > 0
    small = y[:, 6] - y[:, 7] <= p.CUTOFF
    lost = hit & ~now
    tied = after[:, 6] == after[:, 7]
    unique = lost & ~tied
    eligible = unique & (count == 1)
    return {
        k: int(m.sum())
        for k, m in {
            "narrow": hit & small,
            "wide": hit & ~small,
            "lostN": lost & small,
            "lostW": lost & ~small,
            "newTies": lost & tied,
            "multiple": unique & (count > 1),
            "same": eligible & (after[:, 4] == y[:, 5]),
            "different": eligible & (after[:, 4] != y[:, 5]),
            "gained": ~hit & now,
            "tieBefore": hit & (count > 1),
            "uniqueN": eligible & small,
            "sameN": eligible & small & (after[:, 4] == y[:, 5]),
        }.items()
    }


def summary(rows):
    return {k: sum(x[k] for x in rows) for k in rows[0]}


def passed(b, x):
    n, w = b["narrow"], b["wide"]
    xs = x["narrow"] + x["wide"]
    unique = b["same"] + b["different"]
    return (
        min(n, w, unique) >= 10
        and xs > 0
        and b["lostN"] * w > b["lostW"] * n
        and 5 * b["same"] >= 4 * unique
        and (b["lostN"] + b["lostW"]) * xs > (x["lostN"] + x["lostW"]) * (n + w)
    )


def transfer(frames):
    result = {}
    for panel in ("1", "2"):
        result[panel] = {}
        for state in ("d7", "p7", "d0"):
            groups = {
                letter: summary(
                    [
                        r["strata"][state]
                        for key, pair in frames.items()
                        if key.startswith(panel + ".change.")
                        for z, r in pair.items()
                        if (key[-1] == z) == (letter == "B")
                    ]
                )
                for letter in "BX"
            }
            result[panel][state] = {**groups, "pass": passed(groups["B"], groups["X"])}
    return result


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
    frame["projection"] = {k: stack("stats", k)[:, 0].sum(0).tolist() for k in "pd"}
    count = fetch("second_count")[:, 0]
    frame["strata"] = {k: strata(y, states[k][:, 0], count) for k in ("d7", "d0", "p7")}
    frame["delta"] = {k: (v[:, 0] - base).mean(0).tolist() for k, v in scores.items()}
    frame["levels"] = {k: v[:, 0, :4].mean(0).tolist() for k, v in states.items()}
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

    parts = [
        *p.FACTORS,
        *("raw" + s for s in p.STREAMS),
        *("mix" + s for s in p.STREAMS),
        *p.EXTRA,
    ]

    def support(metric):
        return [
            k
            for k in parts
            if all(
                out[mode + op + k + "." + metric] == -1
                for mode in "pd"
                for op in ("Only", "Need")
            )
        ]

    negative = all(out[k + ".gap"] == -1 for k in ("total", "pA", "dA"))

    def large(k):
        for mode in "pd":
            base = mode + ("Onlyvalue" if k.startswith("raw") else "A")
            if out[base + ".gap"] != -1:
                return False
            for row in rows:
                m = row["means"]
                if (
                    m[base][0] >= 0
                    or max(m[mode + op + k][0] for op in ("Only", "Need"))
                    > m[base][0] / 2
                ):
                    return False
        return True

    good = support("gap")
    return {
        "votes": out,
        "negative": negative,
        "gap": good,
        "frozen": support("frozen"),
        "majority": [k for k in good if negative and large(k)],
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
