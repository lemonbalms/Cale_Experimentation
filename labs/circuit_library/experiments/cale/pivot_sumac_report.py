"""Paired effects across endpoints, cue, wording and two independent panels."""

import json

import numpy as np

from experiments.cale import pivot_fennel_select as prior
from experiments.cale import pivot_mint_report as old
from experiments.cale import pivot_sumac as p
from experiments.cale.causal_stats import check
from experiments.cale.pivot_mint_data import geometry
from experiments.cale.pivot_pine_data import check_scores

TOKENS = (
    "9b67ca0dfef2c01cb18bc67315d0417b1a643651ea1506386258b077bbeb8b0b",
    "a76e7223d6e088dfcb71a7688ab15cc7888372f76e834b7f9891c602eceef0ba",
    "7d3838991365dd0a294086cf8827231b4b29991749757be8bfe1fa426de6eac2",
)
MODES = ("rest", *p.DEST)
ARMS = (*p.DEST, "ref", "ref")


def validate(row, truth):
    y = row["live"]
    a = row["arms"]
    check(
        set(y) == set(MODES) and set(row["start"]) == set(p.DEST) and len(a) == 5,
        "modes",
    )
    cells = [*y.values(), *row["start"].values()]
    for x in a:
        check(set(x) == set(p.INTERVENE + p.ALTER), "complete interventions")
        cells.extend(x[k] for k in p.INTERVENE)
        for k in p.ALTER:
            left, right = x[k]
            cells.extend((left, right))
    check_scores(cells, truth)
    for j, c in enumerate("ABCD"):
        mask = truth == ord(c) - 33
        z = np.asarray(cells)[:, mask]
        check(np.array_equal(z[..., 4], z[..., j]), "true endpoint score")
    check(len(row["permutation"]) == 3 and len(row["norms"]) == 3, "controls")
    for i, error in enumerate(row["permutation"]):
        check(
            set(error) == (set(MODES) if i == 0 else {"rest", "ref"})
            and all(
                (size == 0) == (n == 0) and size >= 0 and n >= 0
                for size, n in error.values()
            ),
            "complete permutation check",
        )
        norm = row["norms"][i]
        check(
            set(norm) == set(p.ALTER)
            and all(np.isfinite(t) and t > 0 for t in norm.values()),
            "edit norm",
        )
    for k in MODES:
        a, b, c = [
            prior.numbers(row["factors"][k][field], (64, 2))
            for field in ("act", "up", "mid")
        ]
        check(np.allclose(a * b, c, rtol=0.004, atol=1e-35), "BF16 product")


def load(root):
    hashes = {}

    def read(name):
        return prior.read(root, name, hashes)

    spec = read("pivot-sumac-inputs.json")
    rank = read("pivot-565/ranking.json")
    check(
        spec == p.spec()
        and [row[:2] for row in rank["groups"]] == list(map(list, p.GROUPS)),
        "prior pairs",
    )
    records = []
    jobs = []
    seals = []
    for j in range(3):
        prior_name = f"pivot-565/screen-{j}.json"
        ref = read(prior_name)
        name = f"pivot-569/trace-{j}.json"
        r = read(name)
        v = read(f"pivot-569/sumac-{j}.json")
        check(
            hashes[prior_name] == rank["hashes"][prior_name]
            and r["spec"] == spec
            and r["job"] == v["job"] == j
            and r["weights"] == ref["weights"]
            and r["blocks"] == ref["blocks"]
            and r["source"] == ref["source"]
            and r["tokens"] == TOKENS[j]
            and r["permutation_layers"] == 40
            and r["undo_layers"] == 2
            and len(r["rows"]) == len(v["rows"]) == 24
            and len(r["fold"]) == 38
            and all(
                a == 48 and 0 <= c <= 48 and 174 - 64 * c <= b <= 174
                for a, b, c in r["fold"]
            ),
            "execution",
        )
        check(
            v["trace"] == hashes[name]
            and v["weights"]
            == {k: q for k, q in r["weights"].items() if k != "source38"},
            "checkpoint and trace",
        )
        for i, (t, row) in enumerate(zip(r["rows"], v["rows"], strict=True)):
            check(
                len(t["calls"]) == 9
                and all(tuple(x) in ((64, 0), (1, 0), (0, 1)) for x in t["calls"])
                and len(bytes.fromhex(t["sealed"])) == 32,
                "execution calls",
            )
            prior.numbers(t["geometry"], (2, 2, 3, 3))
            seals.append(t["sealed"])
            truth = np.array(
                [
                    ord(w[5 * (i % 2)]) - 33
                    for pair in p.words(i // 12, i // 4 % 3)[j::3]
                    for w in pair
                ]
            )
            validate(row, truth)
        records.append(r)
        jobs.append(v)
    norms = jobs[0]["rows"][0]["norms"]
    check(
        all(row["norms"] == norms for v in jobs for row in v["rows"])
        and len(set(seals)) == 72,
        "common norms and unique states",
    )
    for k in ("bundle", "prior"):
        check(
            len({v[k] for v in jobs}) == 1 and len(bytes.fromhex(jobs[0][k])) == 32,
            "same private weights",
        )
    return records, jobs, hashes, norms


def effects(ref, src, start, x):
    d = {"live": ref - src, "value": ref - start}
    for name in p.INTERVENE:
        d[name] = ref - x[name] if name.startswith("hold") else x[name] - start
    d["aAfter"] = d["ab"] - d["b"]
    d["bAfter"] = d["ab"] - d["a"]
    d["interact"] = d["aAfter"] - d["a"]
    d["aMinusB"] = d["a"] - d["b"]
    for k in "ab":
        g, u = d["g" + k], d["u" + k]
        d["pref" + k] = g - u
        d["gateAfter" + k] = d[k] - u
        d["upAfter" + k] = d[k] - g
        d["product" + k] = d[k] - u - g
    for k in p.ALTER:
        left, right = x[k]
        d[k] = d["value"] - (right - left)
        d["native_" + k] = ref - right
    d["offInteraction"] = d["offab"] - d["offa"] - d["offb"]
    return d


def metrics(z, truth):
    lead = z[..., 4] - np.where(z[..., 5] == truth, z[..., 8], z[..., 7])
    return np.stack((z[..., 1], z[..., 3], z[..., 3] - z[..., 1], lead > 0, lead), -1)


def interleave(workers):
    # Each worker holds both endpoints for every third stem.
    pairs = np.asarray(workers).reshape(3, 32, 2, 9)
    return pairs.transpose(1, 0, 2, 3).reshape(96, 2, 9)


def collect(rows, earlier, i, ratios):
    bound = i // 4 % 3
    truth = np.array(
        [[ord(w[5 * (i % 2)]) - 33 for w in pair] for pair in p.words(i // 12, bound)]
    )

    def measure(*path):
        def get(x):
            for k in path:
                x = x[k]
            return x

        z = interleave([get(r) for r in rows])
        for tok in (33, 35):
            mask = truth == tok
            check(
                np.array_equal(z[..., 4][mask], z[..., tok - 32][mask]), "paired truth"
            )
        return metrics(z, truth)

    live = {k: measure("live", k) for k in MODES}
    ref = live["ref"]
    start = {k: measure("start", k) for k in p.DEST}
    arms = []
    for j, k in enumerate(ARMS):
        x = {a: measure("arms", j, a) for a in p.INTERVENE}
        for a in p.ALTER:
            x[a] = [measure("arms", j, a, q) for q in range(2)]
        arms.append(effects(live[k], live["rest"], start[k], x))
    values = {}
    frame = {}
    for g, code in enumerate(p.GROUPING[bound]):
        margin = ref[:, g, 4].reshape(4, 24)
        wins = (margin > 0).sum(1)
        eligible = bool(
            wins.sum() >= 80 and wins.min() >= 17 and margin.mean(1).min() > 0
        )
        geo = geometry([t["geometry"][g] for t in earlier])
        gates = {}
        for family, ids in [("rot", [0, 1, 2]), ("peer", [0, 3, 4])]:
            extra = (
                ("live", "value")
                if family == "rot"
                else tuple("native_" + op for op in p.ALTER)
            )
            for name in p.EFFECTS + extra:
                key = code + "_" + family + "_" + name
                match = not name.startswith("native_") or all(
                    0.95 <= a <= 1.05 for a in ratios[name[7:]]
                )
                gates[key] = eligible and geo["matched"] and match
                for q, field in enumerate(p.FIELDS):
                    values[key + "." + field] = np.stack(
                        [arms[h][name][:, g, q] for h in ids], 1
                    )

        def movement(mat, g=g):
            return [
                int((ref[:, g, 3] > mat[:, g, 3]).sum()),
                int((ref[:, g, 3] < mat[:, g, 3]).sum()),
            ]

        flips = {op: movement(measure("arms", 0, op, 1)) for op in p.ALTER}
        frame[code] = {
            "eligible": eligible,
            "wins": wins.tolist(),
            "margin": margin.mean(1).tolist(),
            "geometry": geo,
            "gates": gates,
            "live": {k: v[:, g].mean(0).tolist() for k, v in live.items()},
            "flips": flips,
        }
    return values, frame


def contrast(out, gates, prefix, left, right):
    for k in p.COMPARE:
        for family in ("rot", "peer"):
            if (k.startswith("native") and family == "rot") or (
                k in ("live", "value") and family == "peer"
            ):
                continue
            suffix = "_" + family + "_" + k
            new = prefix + suffix
            a, b = left[0] + suffix, right[0] + suffix
            gates[new] = left[2][a] and right[2][b]
            for field in (".B", ".gap"):
                out[new + field] = left[1][a + field] - right[1][b + field]


def main(root=p.ROOT):
    records, jobs, hashes, norms = load(root)
    check(old.p.FAMILY == p.FAMILY, "sign threshold")
    ratios = {k: [v[k] / norms[0][k] for v in norms[1:]] for k in p.ALTER}
    errors = [
        pair
        for v in jobs
        for row in v["rows"]
        for h in row["permutation"]
        for pair in h.values()
    ]
    frames, trials, panels, words = {}, {}, {}, {}
    weights = old.draws(p.SEED)
    for panel in range(2):
        for w in ("copy", "report"):
            results = []
            for cue in ("first", "last"):
                key = f"{panel + 1}.{cue}.{w}"
                out, frame = {}, {}
                for bound in range(3):
                    i = panel * 12 + bound * 4 + p.LABELS.index(w + "_" + cue)
                    a, b = collect(
                        [v["rows"][i] for v in jobs],
                        [v["rows"][i] for v in records],
                        i,
                        ratios,
                    )
                    out.update(a)
                    frame.update(b)
                gates = {k: x for v in frame.values() for k, x in v["gates"].items()}
                for a, b in p.PAIRS:
                    contrast(out, gates, a + "-" + b, (a, out, gates), (b, out, gates))
                frames[key] = frame
                trials[key] = old.test_effects(out, gates, weights)
                results.append((out, gates))
            out, gates = {}, {}
            for code in p.CODES:
                contrast(out, gates, code, (code, *results[1]), (code, *results[0]))
            trials[f"{panel + 1}.diff.{w}"] = old.test_effects(out, gates, weights)
    for cue in ("first", "last", "diff"):
        for w in ("copy", "report"):
            key = cue + "." + w
            panels[key] = old.agree(
                *(trials[str(j) + "." + key]["verdict"] for j in (1, 2))
            )
        words[cue] = old.agree(panels[cue + ".copy"], panels[cue + ".report"])
    tails = sum(len(t["labels"]) * 6 for t in trials.values())
    check(tails == p.TAILS <= p.FAMILY, "coverage")
    return {
        "spec": p.spec(),
        "hashes": hashes,
        "frames": frames,
        "trials": trials,
        "norms": norms,
        "ratios": ratios,
        "tails": tails,
        "panels": panels,
        "words": words,
        "permutation": {
            "max": max(x[0] for x in errors),
            "changed": sum(x[1] for x in errors),
            "cases": len(errors) * 64,
        },
        "passing": {k: sum(bool(s) for s in v.values()) for k, v in words.items()},
    }


if __name__ == "__main__":
    print(json.dumps(main(), allow_nan=False, separators=(",", ":")))
