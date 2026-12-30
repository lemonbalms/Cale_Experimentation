"""Test individual clamps, crossed factor changes and a prospective two-row reader."""

import json

import numpy as np

from experiments.cale import pivot_anise_report as prior
from experiments.cale import pivot_chervil as p
from experiments.cale.causal_stats import check
from experiments.cale.pivot_caper_report import geometry

old, parent, GROUPS = prior.old, prior.parent, prior.GROUPS
TOKENS = [
    "4a58cc90716842368293a723429e717f6fcc32827e2bb2fb844fdf010c7522bd",
    "a4a59513873e55eb125c938644215de663ecd5789175e160db0e35d6badea90d",
    "8c85ba1a9f3d6a616bb96f267e84e820411bf577ba576a0fb0b216a389ddeb2e",
]


def truth(i):
    return np.array(
        [
            [ord(w[5 * (i % 2)]) - 33 for w in pair]
            for pair in p.words(i // 8, i // 4 % 2)
        ]
    )


def load(root):
    hashes = {}

    def read(k):
        return parent.prior.read(root, k, hashes)

    spec = read("pivot-chervil-inputs.json")
    prev = read("pivot-caper.json")
    check(
        spec == p.spec()
        and prev["spec"] == p.old.spec()
        and prev["tails"] == p.old.TAILS,
        "prior",
    )
    records, jobs = [], []
    seals = set()
    for j in range(3):
        name = f"pivot-581/trace-{j}.json"
        ref = read(name)
        trace = f"pivot-585/trace-{j}.json"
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
            and len(r["rows"]) == 16
            and len(r["fold"]) == 38
            and all(
                a == 32 and 0 <= c <= 32 and 158 - 64 * c <= b <= 158
                for a, b, c in r["fold"]
            ),
            "execution",
        )
        v = read(f"pivot-585/chervil-{j}.json")
        prior_job = read(f"pivot-581/caper-{j}.json")
        check(
            v["job"] == j
            and v["trace"] == hashes[trace]
            and hashes[f"pivot-581/caper-{j}.json"]
            == prev["hashes"][f"pivot-581/caper-{j}.json"]
            and v["prior"] == prior_job["prior"]
            and v["weights"] == prior_job["weights"]
            and len(v["rows"]) == 16,
            "native",
        )
        if j == 0:
            digest, size = v["reader"], v["bytes"]
            check(len(bytes.fromhex(digest)) == 32 and 8224 < size < 8704, "module")
            library, seal = v["library"], v["seal"]
            check(
                library["prior"] == v["prior"]
                and library["numbers"] == 8
                and library["donors"] == 1536
                and library["source"] == p.old.old.old.spec()
                and prev["seal"] == seal == p.SEAL
                and prev["library"] == library,
                "bank",
            )
        check(
            digest == v["reader"]
            and size == v["bytes"]
            and library == v["library"]
            and seal == v["seal"],
            "same frozen bank",
        )
        for i, (t, row) in enumerate(zip(r["rows"], v["rows"], strict=True)):
            check(
                len(t["calls"]) == 9
                and all(tuple(x) in ((64, 0), (1, 0), (0, 1)) for x in t["calls"])
                and len(bytes.fromhex(t["sealed"])) == 32,
                "execution calls",
            )
            parent.prior.numbers(t["geometry"], (2, 2, 3, 3))
            seals.add(t["sealed"])
            check(row["baseline"] == t["baseline"], "held-out original")
            alt = v["rows"][i ^ 1]
            parent.prior.numbers(row["prediction"], (64, 4))
            x = parent.prior.numbers(row["base"], (2, 2, 64, 2))
            check(np.array_equal(x[::-1], alt["base"]), "paired bases")
            for letter in "DB":
                r1 = row["products"][letter]
                ys = parent.prior.numbers(r1["operands"], (2, 2, 64, 2))
                check(
                    np.array_equal(ys[::-1], alt["products"][letter]["operands"])
                    and set(r1["mid"]) == set(p.CELLS[:16]),
                    "paired factors",
                )
                for v1 in r1["mid"].values():
                    parent.prior.numbers(v1, (64, 2))
            check(row["host"] == alt["peer"], "paired dose")
            scores = [row[k] for k in ("baseline", "liveR")]
            arms = row["arms"]
            check(
                len(arms) == 5
                and all(set(a) == set(p.ARMS) for a in arms)
                and all(len(row[k]) == 2 for k in ("host", "peer")),
                "layout",
            )
            scores.extend(z for a in arms for z in a.values())
            answer = truth(i)[j::3].ravel()
            parent.check_scores(scores, answer)
            for tok in (33, 35):
                z = np.asarray(scores)[:, answer == tok]
                check(
                    np.array_equal(z[..., 4], z[..., tok - 32]), "score matches truth"
                )
        records.append(r)
        jobs.append(v["rows"])
    check(len(seals) == 48, "unique states")
    return records, jobs, hashes, library, seal, digest, size


def effects(scores):
    d = {k: scores[k + "D"] - scores[k + "B"] for k in p.CELLS}
    d.update({k: d[x] - d[y] for k, (x, y) in p.DIFS.items()})
    return d


def needs(name):
    out = {"hostD", "hostB"}
    if any(
        k not in ("HH", "HZ", "ZH", "cutA_H", "cutB_H")
        for k in p.DIFS.get(name, (name,))
    ):
        out.update(("peerD", "peerB"))
    return out


def interleave(a):
    a = np.asarray(a)
    check(a.shape[:2] == (3, 64), "paired order")
    return a.reshape(3, 32, 2, -1).transpose(1, 0, 2, 3).reshape(96, 2, -1)


def readout(pred, actual, score, answer):
    # The 223 response was negative on D in the earlier study, hence reversed polarity.
    out = {}
    for j, name in enumerate(("reader", "gate", "up", "pair223", "constant")):
        first = pred[:, j] if j < 4 else np.ones(96)
        raw = actual[:, 0 if j == 3 else 1]
        value = first if j == 3 else -first
        out[name] = {
            "product": int((first * raw > 0).sum()),
            "logit": int((value * score > 0).sum()),
            "label": int((value * np.where(answer == 33, 1, -1) > 0).sum()),
            "zero": int((value == 0).sum()),
            "error": float(np.mean(abs(first - raw))) if j < 4 else None,
        }
    return out


def collect(rows, logs, i):
    answer = truth(i)

    def measure(*path):
        def get(o):
            for k in path:
                o = o[k]
            return o

        z = parent.interleave([get(row) for row in rows])
        for tok in (33, 35):
            mask = answer == tok
            check(
                np.array_equal(z[..., 4][mask], z[..., tok - 32][mask]), "paired truth"
            )
        return parent.metrics(z, answer)[..., [0, 2, 3, 4]]

    native, prior = map(measure, ("baseline", "liveR"))
    data, frame = {}, {}
    for z, code in enumerate(p.GROUPING[i // 4 % 2]):
        n = native[:, z]

        margin = n[:, 3].reshape(4, 24)
        wins = (margin > 0).sum(1)
        eligible = bool(
            wins.sum() >= 80 and wins.min() >= 17 and margin.mean(1).min() > 0
        )
        u = parent.geometry([r["geometry"][z] for r in logs])
        gates, moves = {}, {}
        geo = {}
        for kind in ("host", "peer"):
            geo.update(
                geometry([row[kind][z] for row in rows], [kind + "D", kind + "B"])
            )
        scores = {}
        for part in p.ARMS:
            actual = np.stack([measure("arms", a, part)[:, z] for a in range(5)], 1)
            scores[part] = actual
            flips = n[:, None, 2] - actual[:, :, 2]
            moves[part] = np.stack([(flips > 0).sum(0), (flips < 0).sum(0)], 1).tolist()
        for name, arr in effects(scores).items():
            for family, idx in GROUPS.items():
                tag = f"{code}_{family}_{name}"
                gates[tag] = (
                    eligible
                    and u["matched"]
                    and all(geo[k][family]["matched"] for k in needs(name))
                )
                for j, field in enumerate(p.FIELDS):
                    data[tag + "." + field] = arr[:, idx, j]
        pred = interleave([r["prediction"] for r in rows])[:, z]
        products = {}
        for k in p.CELLS[:16]:
            x, y = (
                interleave([r["products"][l]["mid"][k] for r in rows])[:, z]
                for l in "DB"
            )
            products[k] = x - y
        score = scores["HHD"][:, 0, 0] - scores["HHB"][:, 0, 0]
        frame[code] = {
            "eligible": eligible,
            "wins": wins.tolist(),
            "U": u,
            "live": (n - prior[:, z]).mean(0).tolist(),
            "products": {k: v.mean(0).tolist() for k, v in products.items()},
            "reader": readout(pred, products["HH"], score, answer[:, z]),
            "gates": gates,
            "diagnostics": geo,
            "moves": moves,
        }
    return data, frame


def decide(v, c):
    def yes(name, sign=1):
        return all(v[f"{c}_{fam}_{name}.B"] == sign for fam in GROUPS)

    def change(k, diff):
        return yes("HH", -1) and yes(k) and yes(diff)

    flip = change("OO", "transfer")
    return {
        "switch": flip,
        "A_alone": change("OH", "replaceA"),
        "B_alone": change("HO", "replaceB"),
        "A_required": flip and yes("HO", -1) and yes("afterB"),
        "B_required": flip and yes("OH", -1) and yes("afterA"),
        "withoutA": yes("cutA_H", -1) and yes("cutA_O") and yes("physA"),
        "withoutB": yes("cutB_H", -1) and yes("cutB_O") and yes("physB"),
        "offset": change("base", "baseShift"),
        "absolute": change("abs", "absShift"),
        "level": change("guBase", "deltaBase"),
        "increment": change("guStep", "deltaStep"),
        "contrast": yes("diffGU"),
    }


def qualify(frames):
    cases = [
        cell["reader"]["reader"] for row in frames.values() for cell in row.values()
    ]
    return {
        k: min(row[k] for row in cases) >= 87 for k in ("product", "logit", "label")
    }


def main(root=p.ROOT):
    records, jobs, hashes, library, seal, digest, size = load(root)
    check(p.FAMILY == old.p.FAMILY, "threshold")
    weights = old.draws(p.SEED)
    frames, trials, panels, words = {}, {}, {}, {}
    for panel in range(2):
        for label, wording in enumerate(p.LABELS):
            w, cue = wording.split("_")
            key = f"{panel + 1}.{cue}.{w}"
            out, frame = {}, {}
            for b in range(2):
                i = 8 * panel + 4 * b + label
                v, f = collect(
                    [r[i] for r in jobs], [log["rows"][i] for log in records], i
                )
                out.update(v)
                frame.update(f)
            gates = {k: q for cell in frame.values() for k, q in cell["gates"].items()}
            frames[key] = frame
            trials[key] = old.test_effects(out, gates, weights)
    for cue in ("first", "last"):
        for w in ("copy", "report"):
            key = cue + "." + w
            panels[key] = old.agree(
                *(trials[str(j) + "." + key]["verdict"] for j in (1, 2))
            )
        words[cue] = old.agree(panels[cue + ".copy"], panels[cue + ".report"])
    tails = sum(len(v["labels"]) * 6 for v in trials.values())
    check(tails == p.TAILS <= p.FAMILY, "coverage")
    passing = {
        cue: decide(words[cue], code) for cue, code in (("first", "DB"), ("last", "BD"))
    }
    return {
        "spec": p.spec(),
        "reader": {"sha": digest, "bytes": size, "passed": qualify(frames)},
        "hashes": hashes,
        "library": library,
        "seal": seal,
        "frames": frames,
        "trials": trials,
        "panels": panels,
        "words": words,
        "tails": tails,
        "passing": passing,
    }


if __name__ == "__main__":
    print(json.dumps(main(), separators=(",", ":"), allow_nan=False))
