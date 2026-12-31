"""Test layer 36 mediation and head-specificity in four independent blocks."""

import json
from functools import reduce

import numpy as np

from experiments.cale import pivot_cress_report as prior
from experiments.cale import pivot_mixer as mixer
from experiments.cale import pivot_rooibos as p
from experiments.cale.causal_stats import check
from experiments.cale.pivot_cress_breakdown import transitions
from experiments.cale.pivot_hyssop_report import geometry, length_gate, source_geometry
from experiments.cale.pivot_lovage_report import (
    B_ROW,
    metrics,
    passed,
    rank,
    strata,
    summary,
)
from experiments.cale.pivot_tulsi_report import valid

old, parent = prior.old, prior.parent
TOKENS = [
    "6d2476e1ba8a07dbd64c90f962e064b791b1ad192307690a284f9b896196edab",
    "f6a024aa4d59ea9a1237045c9d658560959accdd162c9d40a9680569fb8f7fa7",
    "4109dced33adea607caf1891eaff59c7bcbf3af380bc4179721bda88b3137700",
]
SOURCES = ["p7", "d0", "d7", *(f"u{k}" for k in p.MASKS)]


def verify(row, i, j):
    n = parent.prior.numbers
    check(
        len(row["calls"]) == 4
        and all(tuple(a) in ((64, 0), (1, 0), (0, 1)) for a in row["calls"]),
        "tail passes",
    )
    check(
        set(row["arms"]) == set(p.ARMS)
        and set(row["geo"]) == set(row["alpha"]) == set(SOURCES),
        "direction coverage",
    )
    for key in SOURCES:
        vals = n(row["alpha"][key], (64,))
        check(len(row["geo"][key]) == 2, "both placements")
        for z, geo in enumerate(row["geo"][key]):
            check(
                np.isclose(geo["energy"][1], np.square(vals[z::2]).sum()), "projection"
            )
            geometry(geo, n)
    check(set(row["match"]) == set(p.MATCH), "matched controls")
    for c in row["match"].values():
        check((n(c["norms"], (64, 3)) >= 0).all(), "probe lengths")
    check(set(row["weighted"]) == set(row["coeff"]) == set(p.WEIGHT_TESTS), "weights")
    for key in p.WEIGHT_TESTS:
        n(row["coeff"][key], (3, 64))
        check(len(row["weighted"][key]) == 3, "three weight tests")
    verify_scores(row, i, j, n)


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
    for grid in row["weighted"].values():
        scores.extend(grid)
    data = n(scores, (368, 64, 8))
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

    spec = read("pivot-rooibos-inputs.json")
    prev = read("pivot-tulsi.json")
    check(
        spec == p.spec()
        and prev["spec"] == p.old.spec()
        and prev["tails"] == p.old.TAILS,
        "design",
    )
    jobs, edits = [], []
    for j in range(3):
        name = f"pivot-617/prefix-{j}.json"
        ref = read(name)
        name2 = f"pivot-621/prefix-{j}.json"
        t = read(name2)
        trace = read(f"pivot-621/trace-{j}.json")
        check(
            trace["job"] == j
            and trace["mixer"] == mixer.WEIGHTS
            and trace["vocabulary"] == B_ROW
            and trace["prefix"] == hashes[name2]
            and trace["spec"] == spec
            and len(trace["rows"]) == 48
            and trace["undo_layers"] == trace["permutation_layers"] == 4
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
            len(t["rows"]) == 48
            and len(set(t["rows"])) == 48
            and all(len(k) == 64 for k in t["rows"])
            and t["permutation_layers"] == 36
            and t["undo_layers"] == 0
            and len(t["fold"]) == 36
            and all(
                a == 96 and 0 <= c <= 96 and 222 - 64 * c <= b <= 222
                for a, b, c in t["fold"]
            ),
            "coverage",
        )
        for i, row in enumerate(trace["rows"]):
            verify(row, i, j)
        jobs.append(trace["rows"])
        edits.append(trace["edits"])
    check(
        all(x == edits[0] for x in edits) and set(edits[0]) == set(p.WEIGHTS),
        "worker matrices",
    )
    for bank in edits[0].values():
        check(
            len(bank["sha"]) == 64 and set(bank["geometry"]) == set(p.CUTS),
            "weight identity",
        )
        parent.prior.numbers(list(bank["geometry"].values()), (3, 3))
    check(edits[0]["h22"]["sha"] == edits[0]["attention"]["sha"], "same attention bank")
    return jobs, hashes, edits[0]


def axes(op):
    if op == "total":
        return ["d7"]
    if op[0] in "pd" and op[1].isupper():
        return ["p7"] if op[0] == "p" else ["d0", "d7"]
    tag = op.split("Only")[0].split("Need")[0]
    return [v for v in p.PAIRS[tag] if v != "p0"]


def collect(jobs, i, z, edits):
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
    geom = {k: source_geometry([r["geo"][k][z]["gram"] for r in rows]) for k in SOURCES}
    frame = {
        "wins": base[:, 3].reshape(4, 24).sum(1).astype(int).tolist(),
        "ties": int((y[:, 6] == y[:, 7]).sum()),
        "qualified": qualified,
        "paired": paired,
        "geometry": geom,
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
    frame["alpha"] = {k: fetch("alpha", k).mean().item() for k in SOURCES}
    count = fetch("second_count")[:, 0]
    frame["strata"] = {
        k: strata(y, states[k][:, 0], count) for k in ("d7", "d0", "p7", "u1", "u31")
    }
    frame["delta"] = {k: (v[:, 0] - base).mean(0).tolist() for k, v in scores.items()}
    frame["levels"] = {k: v[:, 0, :4].mean(0).tolist() for k, v in states.items()}
    frame["means"] = {}
    flags, items = {}, {}
    raw = {key: scores[a] - scores[b] for key, (a, b) in p.PAIRS.items()}
    for name, d in raw.items():
        frame["means"][name] = d[:, 0].mean(0).tolist()
        for family, idx in p.FAMILIES.items():
            tag = f"{z}_{family}_{name}"
            flags[tag] = paired and all(geom[k][family]["matched"] for k in axes(name))
            for h, field in enumerate(p.FIELDS):
                items[tag + "." + name + "." + field] = d[:, idx, h]
    for key in p.NEIGHBORS:
        tag = f"{z}_neighbor_{key}"
        flags[tag] = paired
        group = np.stack(
            [raw[key.replace("22", j)][:, 0] for j in ("22", "21", "23")], 1
        )
        for h, field in enumerate(p.FIELDS):
            items[tag + "." + key + "." + field] = group[:, :, h]
    frame["weights"] = {}
    for name, key in p.WEIGHT_TESTS.items():
        kind = name[3:] if name.startswith("cut") else name[4:]
        v = np.stack([metrics(fetch("weighted", name, j)) for j in range(3)], axis=1)
        change = scores[key][:, :1] - v
        tag = f"{z}_weight_{name}"
        flags[tag] = paired and valid(edits[kind]["geometry"])
        frame["weights"][name] = {
            "contrasts": change.mean(0).tolist(),
            "alpha": [fetch("coeff", name, j).mean().item() for j in range(3)],
        }
        for h, field in enumerate(p.FIELDS):
            items[tag + "." + name + "." + field] = change[:, :, h]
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
    for k, v in words.items():
        grouped.setdefault(k.split(".", 1)[1], []).append(v)
    votes = {}
    for key, vals in grouped.items():
        label = key.split(".")[0]
        expected = (
            2
            if label in p.WEIGHT_TESTS
            else (
                6
                if label in [op + "14" for op in p.MATCH] or label in p.NEIGHBORS
                else 4
            )
        )
        check(len(vals) == expected, "comparison coverage")
        votes[key] = vals[0] if len(set(vals)) == 1 else 0

    def sign(names, field="gap"):
        return all(votes[k + "." + field] == -1 for k in names)

    base = ["total", "pA", "dA"]
    pair = [op + "14" for op in p.MATCH]
    negative = sign(base)
    stream = negative and sign(pair)
    ratios = [
        r["means"][op + "14"][0] / r["means"][op[0] + "A"][0]
        for op in p.MATCH
        for r in rows
        if r["means"][op[0] + "A"][0] < 0
    ]
    majority = stream and len(ratios) == 4 * len(rows) and min(ratios) >= 0.50
    sources = [term for term in p.BITS if sign(["put" + term, "drop" + term])]
    serial = [
        term
        for term in sources
        if stream
        and sign(
            [
                op + term + which + "14"
                for op in ("put", "drop")
                for which in ("Only", "Need")
            ]
        )
    ]
    # The parent of each subcontrast is the matching full put/drop of Y36.
    if "carry" not in serial:
        serial = []

    def parent_of(term, op):
        return "pA" if term == "carry" else op + "carry"

    strong = [
        term
        for term in serial
        if all(
            r["means"][parent_of(term, op)][0] < 0
            and 2 * r["means"][op + term][0] <= r["means"][parent_of(term, op)][0]
            for op in ("put", "drop")
            for r in rows
        )
    ]
    affected = [k for k in p.WEIGHTS if sign(["cut" + k, "solo" + k])]
    return {
        "votes": votes,
        "negative": negative,
        "stream": stream,
        "majority": majority,
        "near": majority and min(ratios) >= 0.85 and max(ratios) <= 1.15,
        "sources": sources,
        "serial": serial,
        "strong": strong,
        "weight_pairs": affected,
        "weights": [k for k in affected if k in serial],
        "fields": {metric: sign(base + pair, metric) for metric in p.FIELDS},
    }


def directional(z, allowed):
    x = z[:, :, :1] - np.concatenate((np.zeros_like(z[:, :, :1]), abs(z[:, :, 1:])), 2)
    yes = (x > 0).sum(0)
    no = (x < 0).sum(0)
    weakest = np.sign(x).reshape(4, 24, -1, 3).sum(1).min(0)
    pv = np.array(
        [old.tail(int(a), int(b)) for a, b in zip(yes.flat, no.flat, strict=True)]
    ).reshape(yes.shape)
    valid = allowed & (weakest > 0).all(1) & (pv < 0.025 / p.FAMILY).all(1)
    return {
        "yes": yes.tolist(),
        "no": no.tolist(),
        "min": weakest.astype(int).tolist(),
        "p": pv.tolist(),
        "pass": valid.tolist(),
    }


def test_effects(items, gates, weights):
    labels = sorted(items)
    a = np.stack([items[name] for name in labels], 1)
    allow = np.array([gates[k.split(".")[0]] for k in labels], bool)
    tests = [directional(x, allow) for x in (a, -a)]
    verdict = np.array(tests[0]["pass"], int) - np.array(tests[1]["pass"], int)
    ci = np.quantile(weights @ a[:, :, 0] / 96, [0.025, 0.975], axis=0)
    return {
        "labels": labels,
        "tests": tests,
        "mean": a.mean(0).tolist(),
        "interval": ci.tolist(),
        "verdict": dict(zip(labels, verdict.tolist(), strict=True)),
    }


def transfer(frames):
    result = {}
    for panel, blocks in enumerate(p.PANELS, 1):
        states = {}
        for k in ("p7", "u31", "u1"):
            groups = {
                letter: summary(
                    [
                        r["strata"][k]
                        for key, pair in frames.items()
                        if int(key[0]) in blocks and ".change." in key
                        for z, r in pair.items()
                        if (key[-1] == z) == (letter == "B")
                    ]
                )
                for letter in "BX"
            }
            states[k] = {**groups, "pass": passed(groups["B"], groups["X"])}
        result[str(panel)] = states
    return result


def main(root=p.ROOT):
    jobs, hashes, edits = load(root)
    check(p.FAMILY == 524288, "threshold")
    weights = old.draws(p.SEED)
    frames, trials, panels, words, passing = {}, {}, {}, {}, {}
    for i in range(48):
        panel, c, w, h = p.indices(i)
        key = f"{panel + 1}.{p.CONTEXTS[c]}.{p.LABELS[w]}.{h}"
        fr, flags, items = {}, {}, {}
        for z in range(2):
            fr[str(z)], g, v = collect(jobs, i, z, edits)
            flags.update(g)
            items.update(v)
        frames[key] = fr
        trials[key] = test_effects(items, flags, weights)
    for c in p.CONTEXTS:
        for w in p.LABELS:
            for h in range(2):
                key = f"{c}.{w}.{h}"
                panels[key] = reduce(
                    old.agree, (trials[f"{j}." + key]["verdict"] for j in range(1, 5))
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
        "edits": edits,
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
