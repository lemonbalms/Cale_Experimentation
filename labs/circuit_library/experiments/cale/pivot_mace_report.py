"""Measure live and clamped responses, including all factorial interactions."""

import json
from functools import reduce

import numpy as np

from experiments.cale import pivot_cress_report as prior
from experiments.cale import pivot_mace as p
from experiments.cale.causal_stats import check
from experiments.cale.pivot_cress_breakdown import transitions

old, parent = prior.old, prior.parent
TOKENS = [
    "0f6e90146080823b48e2e8a89eed7a75985c478c3c60b07ae1937bd19eb76bc9",
    "e5fca0320864f7df5c12d2d853151dcb7958579abea96e67e0b830a350e740b2",
    "e6fbfdedeb88d2a445d6eb7944f10f7a788d238a49fd044da9f0222858d2f039",
]


def verify(row, i, j):
    n = parent.prior.numbers
    check(
        len(row["calls"]) == 16
        and all(tuple(a) in ((64, 0), (1, 0), (0, 1)) for a in row["calls"]),
        "tail passes",
    )
    check(set(row["arms"]) == set(p.ARMS) and len(row["geo"]) == 2, "arms")
    for key in ("u", "g"):
        n(row[key], (64,))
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
        for key in ("u", "g", "fixed", "r38", "r39"):
            n(arm[key], (64,))
        check(
            set(arm["r38"] + arm["r39"]) <= {0, 1}
            and set(arm["scores"]) == {*p.VERTICES[1:], "fixed"},
            "grid",
        )
        scores.extend(arm["scores"].values())
    y = n(scores, (41, 64, 10))
    target = np.array(
        [ord(w[p.position(i)]) - 33 for pair in p.words(i)[j::3] for w in pair]
    )
    rival = np.array([ord(w) - 33 for pair in p.rival(i)[j::3] for w in pair])
    check((target != rival).all(), "rival")
    parent.check_scores(y[..., :9], target)
    parent.check_scores(y[..., [0, 1, 2, 3, 9, 5, 6, 7, 8]], rival)
    for tok, idx in ((target, 4), (rival, 9)):
        mask = tok == 33
        check(np.array_equal(y[:, mask, idx], y[:, mask, 1]), "B alignment")


def load(root):
    hashes = {}

    def read(name):
        return parent.prior.read(root, name, hashes)

    spec = read("pivot-mace-inputs.json")
    prev = read("pivot-cress.json")
    check(
        spec == p.spec()
        and prev["spec"] == p.old.spec()
        and prev["tails"] == p.old.TAILS,
        "design",
    )
    jobs = []
    for j in range(3):
        name = f"pivot-597/trace-{j}.json"
        ref = read(name)
        t = read(f"pivot-601/trace-{j}.json")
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
            and t["permutation_layers"] == 40
            and t["undo_layers"] == 2
            and len(t["fold"]) == 38
            and all(
                a == 48 and 0 <= c <= 48 and 174 - 64 * c <= b <= 174
                for a, b, c in t["fold"]
            ),
            "coverage",
        )
        for i, row in enumerate(t["rows"]):
            verify(row, i, j)
        jobs.append(t["rows"])
    return jobs, hashes


def decompose(values):
    # Invert the subset sums of a 3-factor Boolean cube, keeping each pair intact.
    data = np.stack([values[k] for k in p.VERTICES])
    out = data.copy()
    for bit in (1, 2, 4):
        for mask in range(8):
            if mask & bit:
                out[mask] -= out[mask ^ bit]
    check(np.array_equal(out.sum(0), data[-1]), "factorial closure")
    return {k: float(x.mean()) for k, x in zip(p.VERTICES, out, strict=True)}


def attenuated(means):
    return all(
        2 * abs(means[pre + "joint"][1]) < abs(means[pre + "up"][1])
        for pre in ("", "need_")
    )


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
    base = prior.metrics(y, is_b)
    opposite = prior.metrics(
        prior.prior.interleave([job[i ^ 1]["baseline"] for job in jobs], z),
        code[1 - i % 2] == "B",
    )
    qualified = prior.prior.eligible(base)
    paired = qualified and prior.prior.eligible(opposite)
    geo = [r["geo"][z] for r in rows]
    geom = prior.prior.direct_geometry([r["gram"] for r in geo])
    frame = {
        "wins": base[:, 3].reshape(4, 24).sum(1).astype(int).tolist(),
        "ties": int((y[:, 7] == y[:, 8]).sum()),
        "qualified": qualified,
        "paired": paired,
        "geometry": {k: geom[k] for k in p.FAMILIES},
        "energy": np.sum([r["energy"] for r in geo], 0).tolist(),
        "routes": {},
    }
    us = fetch("u")[:, 0]

    def stack(*keys):
        return np.stack([fetch("arms", arm, *keys) for arm in p.ARMS], 1)

    states = {"000": np.repeat(y[:, None], 5, axis=1)}
    for key in (*p.VERTICES[1:], "fixed"):
        states[key] = stack("scores", key)
    scores = {k: prior.metrics(v, is_b) for k, v in states.items()}
    frame["matrix"] = {k: transitions(y, v[:, 0]).tolist() for k, v in states.items()}
    for k in ("r38", "r39"):
        frame["routes"][k] = stack(k)[:, :, 0].sum(0).astype(int).tolist()
    frame["interaction"] = decompose({k: scores[k][:, 0, 1] for k in p.VERTICES})
    raw = {}
    frame["means"] = {}
    for op, (hi, lo) in p.PAIRS.items():
        d = scores[hi] - scores[lo]
        frame["means"][op] = d[:, 0].mean(0).tolist()
        for h, field in enumerate(p.FIELDS):
            raw[op + "." + field] = d[:, :, h]
    for name, k in zip(p.SCALARS, ("fixed", "u"), strict=True):
        raw[name] = (stack(k)[:, :, 0] - us[:, None]) * (-1 if is_b else 1)
        frame["means"][name] = float(raw[name][:, 0].mean())
    frame["attenuated"] = attenuated(frame["means"])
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

    def passed(*labels):
        return all(out[k] == 1 for k in labels)

    return {
        "votes": out,
        "fixed": passed("fixed.gap", "old_up"),
        "transmission": passed("up.gap", "need_up.gap", "new_up"),
        "reinforcing": passed("joint.gap", "need_joint.gap", "live.gap"),
        "attenuated": all(r["attenuated"] for r in rows),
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
