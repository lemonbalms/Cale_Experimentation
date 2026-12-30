"""Evaluate frozen readers and decompose precision losses at the final head."""

import hashlib
import json

import numpy as np

from experiments.cale import pivot_anise_report as prior
from experiments.cale import pivot_caraway as p
from experiments.cale.causal_stats import check
from experiments.cale.pivot_caper_report import geometry

old, parent, GROUPS = prior.old, prior.parent, prior.GROUPS
TOKENS = [
    "beead56ae4fa67e904e2cd55e0419dd0c6cb6d64f28ec78950498c348fb669ec",
    "554f24c94d9a27bcc66af5897612e0319de96cb5c4a99b5c7822a59b4e835f33",
    "98d05f902c36bde8ed72bcb38bd7d580df79b20dd32b4a8aefc2dd4de7dfdbac",
]


def truth(i):
    return np.array([[ord(w[p.position(i)]) - 33 for w in pair] for pair in p.words(i)])


def load(root):
    hashes = {}

    def read(k):
        return parent.prior.read(root, k, hashes)

    spec = read("pivot-caraway-inputs.json")
    prev = read("pivot-chervil.json")
    check(
        spec == p.spec()
        and prev["spec"] == p.old.spec()
        and prev["tails"] == p.old.TAILS,
        "prior",
    )
    records, jobs = [], []
    older = []
    current = []
    seals = set()
    for j in range(3):
        name = f"pivot-585/trace-{j}.json"
        ref = read(name)
        trace = f"pivot-589/trace-{j}.json"
        r = read(trace)
        check(
            hashes[name] == prev["hashes"][name]
            and r["spec"] == spec
            and r["job"] == j
            and r["weights"] == ref["weights"]
            and r["blocks"] == ref["blocks"]
            and r["source"] == ref["source"]
            and r["tokens"] == TOKENS[j]
            and r["permutation_layers"] == 40
            and r["undo_layers"] == 2
            and len(r["rows"]) == 24
            and len(r["fold"]) == 38
            and all(
                a == 48 and 0 <= c <= 48 and 174 - 64 * c <= b <= 174
                for a, b, c in r["fold"]
            ),
            "execution",
        )
        v = read(f"pivot-589/caraway-{j}.json")
        prior_job = read(f"pivot-585/chervil-{j}.json")
        check(
            v["job"] == j
            and v["trace"] == hashes[trace]
            and hashes[f"pivot-585/chervil-{j}.json"]
            == prev["hashes"][f"pivot-585/chervil-{j}.json"]
            and v["prior"] == prior_job["prior"]
            and v["weights"] == prior_job["weights"]
            and len(v["rows"]) == 24,
            "native",
        )
        if j == 0:
            controls = v["controls"]
        seal = hashlib.sha256(
            (json.dumps(v["controls"], sort_keys=True) + "\n").encode()
        ).hexdigest()
        check(
            v["reader"] == prev["reader"]["sha"] == p.READER
            and controls == v["controls"]
            and controls["reader"] == p.READER
            and controls["source"] == p.old.spec()
            and v["calibration"]
            == seal
            == "fc04bcc6fdc0c553e6a8080661b750682aa4e117d0c22d89a5758f70f0fb1681"
            and v["library"] == prev["library"]
            and v["seal"] == prev["seal"],
            "frozen readers",
        )
        for visited, high in zip(prior_job["rows"], v["precision"], strict=True):
            older.append(precision(visited, high, True))
        for i, (t, row) in enumerate(zip(r["rows"], v["rows"], strict=True)):
            check(
                len(t["calls"]) == 9
                and all(tuple(x) in ((64, 0), (1, 0), (0, 1)) for x in t["calls"])
                and len(bytes.fromhex(t["sealed"])) == 32
                and row["baseline"] == t["baseline"],
                "execution",
            )
            seals.add(t["sealed"])
            n = parent.prior.numbers
            n(t["geometry"], (2, 2, 3, 3))
            n(row["prediction"], (64,))
            n(row["projection"], (64, 2))
            for letter in "DB":
                n(row["products"][letter], (64, 2))
            check(
                len(row["host"]) == 4 and len(row["arms"]) == len(row["high"]) == 5,
                "coverage",
            )
            scores = [row["baseline"], row["liveR"]]
            for arms, hi in zip(row["arms"], row["high"], strict=True):
                check(set(arms) == set(hi) == set(p.ARMS), "all signals")
                for values in hi.values():
                    n(values, (64,))
                scores.extend(arms.values())
            parent.check_scores(scores, truth(i)[j::3].ravel())
            current.append(precision(row, row["high"][0], False))
        records.append(r)
        jobs.append(v["rows"])
    check(len(seals) == 72, "no duplicate seals")
    return (
        records,
        jobs,
        hashes,
        controls,
        {"prior": summary(older), "current": summary(current)},
    )


def bf(x):
    f, e = np.frexp(x)
    return np.ldexp(np.rint(f * 256), e - 8)


def precision(row, hist, previous):
    pred = np.asarray(row["prediction"])
    if previous:
        pred = pred[:, 0]
    check(set(hist) == set(p.ARMS[:6] if previous else p.ARMS), "replay precision")
    x = np.array([row["arms"][0][k] for k in hist])[:, :, 1]
    y = np.array(list(hist.values()))
    check(y.shape == x.shape and np.isfinite(y).all(), "FP64 replay")

    def diff(cell, k):
        return k[list(hist).index(cell + "D")] - k[list(hist).index(cell + "B")]

    z = np.stack(
        [
            pred,
            diff("HH", x),
            diff("HH", y),
            diff("ZH", x),
            diff("ZH", y),
            diff("HZ", x),
            diff("HZ", y),
        ],
        1,
    )
    return z, x.size, int((bf(y) != x).sum()), float(abs(x - y).max())


def summary(rows):
    xs = np.concatenate([a for a, *_ in rows])
    agreement = -np.sign(xs[:, 0:1]) * np.sign(xs[:, 1:])
    result = {}
    for key, index in {
        "all": np.ones(len(xs), dtype=bool),
        "tie": xs[:, 1] == 0,
        "opposite": agreement[:, 0] < 0,
    }.items():
        a = agreement[index]
        result[key] = {
            "n": len(a),
            "correct": (a > 0).sum(0).tolist(),
            "zero": (xs[index, 1:] == 0).sum(0).tolist(),
            "wrong": (a < 0).sum(0).tolist(),
        }
    return {
        **result,
        "dots": sum(r[1] for r in rows),
        "mismatches": sum(r[2] for r in rows),
        "maxError": max(r[3] for r in rows),
    }


def interleave(x):
    v = np.asarray(x)
    check(v.shape[:3] == (2, 3, 64), "balanced worker outputs")
    return v.reshape(2, 3, 16, 4, -1).transpose(2, 1, 0, 3, 4).reshape(96, 4, -1)


def classify(raw, pred, products, logit, answer, original, controls, visible):
    target = np.where(answer == 33, 1, -1)
    hit = {
        "product": pred * products > 0,
        "logit": -pred * logit > 0,
        "reader": -pred * target > 0,
        "present": np.full(len(target), 1 if visible else -1) == target,
        "always": target < 0,
    }
    for j, name in enumerate(("gate", "up")):
        c = controls["rows"][j]
        hit[name] = (raw[:, j] - c["threshold"]) * c["sign"] * target > 0
    top = original[:, 5]
    certain = original[:, 7] > original[:, 8]
    disagree = certain & ((top == 33) != (target == 1))
    return {
        "hits": {k: [int(arr[z::2].sum()) for z in (0, 1)] for k, arr in hit.items()},
        "topB": int(((top == 33) & certain).sum()),
        "targetB": int((target == 1).sum()),
        "ties": int((~certain).sum()),
        "incorrectClass": int(disagree.sum()),
        "followTask": int((disagree & hit["reader"]).sum()),
        "followTop": int((disagree & ((-pred * np.where(top == 33, 1, -1)) > 0)).sum()),
        "zero": int((pred == 0).sum()),
    }


def metrics(y, answer, high):
    margin = y[..., 4] - np.where(y[..., 5] == answer, y[..., 8], y[..., 7])
    return np.stack([y[..., 1], high, margin > 0, margin], -1)


def collect(jobs, records, i, controls):
    def get(*path):
        def fetch(j, h):
            x = jobs[j][i + 6 * h]
            for k in path:
                x = x[k]
            return x

        return interleave([[fetch(j, h) for j in range(3)] for h in range(2)])

    truth_all = np.stack([truth(i), truth(i + 6)], 1).reshape(96, 4)
    base = get("baseline")
    native = metrics(base, truth_all, base[:, :, 1])
    removed = get("liveR")[:, :, 1]
    pred = get("prediction")[:, :, 0]
    projection = get("projection")
    products = (get("products", "D") - get("products", "B"))[:, :, 1]
    table = {
        k: np.stack(
            [
                metrics(get("arms", arm, k), truth_all, get("high", arm, k)[:, :, 0])
                for arm in range(5)
            ],
            2,
        )
        for k in p.ARMS
    }
    frame, data = {}, {}
    u = parent.geometry(
        [r["rows"][ix]["geometry"] for ix in [i, i + 6] for r in records]
    )
    for z, code in enumerate(p.CODES):
        geo = [
            geometry([rows[ix]["host"][z] for rows in jobs], ["D", "B"])
            for ix in (i, i + 6)
        ]
        n = native[:, z]
        margin = n[:, 3].reshape(4, 24)
        wins = (margin > 0).sum(1)
        qualified = bool(
            wins.sum() >= 80 and wins.min() >= 17 and margin.mean(1).min() > 0
        )
        effects = {k: table[k + "D"][:, z] - table[k + "B"][:, z] for k in p.CELLS}
        effects.update({k: effects[a] - effects[b] for k, (a, b) in p.DIFS.items()})
        gates, moves = {}, {}
        for name, val in effects.items():
            for family, idx in GROUPS.items():
                tag = f"{code}_{family}_{name}"
                gates[tag] = (
                    qualified
                    and u["matched"]
                    and all(s[family]["matched"] for q in geo for s in q.values())
                )
                for l, field in enumerate(p.FIELDS):
                    data[tag + "." + field] = val[:, idx, l]
        for part, score in table.items():
            flips = n[:, None, 2] - score[:, z, :, 2]
            moves[part] = np.stack([(flips > 0).sum(0), (flips < 0).sum(0)], 1).tolist()
        stats = classify(
            projection[:, z],
            pred[:, z],
            products[:, z],
            effects["HH"][:, 0, 0],
            truth_all[:, z],
            base[:, z],
            controls,
            code != "N",
        )
        frame[code] = {
            "wins": wins.tolist(),
            "qualified": qualified,
            "live": float((n[:, 0] - removed[:, z]).mean()),
            "U": u,
            "moves": moves,
            "gates": gates,
            "reader": stats,
            "geometry": geo,
        }
    return data, frame


def decide(v, code, sign):
    return {
        field: all(
            v[f"{code}_{fam}_{key}." + field] == sign
            for fam in GROUPS
            for key in ("HH", "ZH", "off140")
        )
        for field in ("B", "B64")
    }


def qualify(frames):
    rows = [
        cell["reader"]["hits"] for frame in frames.values() for cell in frame.values()
    ]
    return {
        k: all(min(row[k]) >= 44 and sum(row[k]) >= 87 for row in rows) for k in rows[0]
    }


def main(root=p.ROOT):
    records, jobs, hashes, controls, precision = load(root)
    check(p.FAMILY == old.p.FAMILY, "threshold")
    weights = old.draws(p.SEED)
    frames, trials, panels, words = {}, {}, {}, {}
    for panel in range(2):
        for template, w in enumerate(p.LABELS):
            for j, cue in enumerate(p.CUES):
                key = f"{panel + 1}.{cue}.{w}"
                i = 12 * panel + 3 * template + j
                out, frame = collect(jobs, records, i, controls)
                gates = {
                    k: q for cell in frame.values() for k, q in cell["gates"].items()
                }
                frames[key] = frame
                trials[key] = old.test_effects(out, gates, weights)
    for cue in p.CUES:
        for w in p.LABELS:
            key = cue + "." + w
            panels[key] = old.agree(
                *(trials[str(j) + "." + key]["verdict"] for j in (1, 2))
            )
        words[cue] = old.agree(panels[cue + ".state"], panels[cue + ".print"])
    tails = sum(len(v["labels"]) * 6 for v in trials.values())
    check(tails == p.TAILS <= p.FAMILY, "coverage")
    passing = {
        cue: {
            code: decide(words[cue], code, 1 if z == j else -1)
            for z, code in enumerate(p.CODES)
        }
        for j, cue in enumerate(p.CUES)
    }
    return {
        "spec": p.spec(),
        "reader": {"sha": p.READER, "passed": qualify(frames)},
        "hashes": hashes,
        "precision": precision,
        "controls": controls,
        "frames": frames,
        "trials": trials,
        "panels": panels,
        "words": words,
        "tails": tails,
        "passing": passing,
    }


if __name__ == "__main__":
    print(json.dumps(main(), separators=(",", ":"), allow_nan=False))
