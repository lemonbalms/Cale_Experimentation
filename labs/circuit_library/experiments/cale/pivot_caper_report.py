"""Exact paired tests of three incoming paths and host-specific factor readout."""

import json

import numpy as np

from experiments.cale import pivot_anise_report as prior
from experiments.cale import pivot_caper as p
from experiments.cale.causal_stats import check

old, parent, GROUPS = prior.old, prior.parent, prior.GROUPS
TOKENS = [
    "bd9ec128fd6f2934cef0eff0ce549b38675069b8db033b44e88c98d3a413c51e",
    "7fe2a7adfeb60d179bf988d03bc6b8f1bc27d0e00f51940830a3bce938767ecc",
    "f9c9f9a71aff180135ba557f92508f16009f2536d38bc0ac929226273c01bce3",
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

    spec = read("pivot-caper-inputs.json")
    prev = read("pivot-dill.json")
    check(
        spec == p.spec()
        and prev["spec"] == p.old.spec()
        and prev["tails"] == p.old.TAILS,
        "prior",
    )
    records, jobs = [], []
    seals = set()
    for j in range(3):
        name = f"pivot-577/trace-{j}.json"
        ref = read(name)
        trace = f"pivot-581/trace-{j}.json"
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
        v = read(f"pivot-581/caper-{j}.json")
        prior_job = read(f"pivot-577/dill-{j}.json")
        check(
            v["job"] == j
            and v["trace"] == hashes[trace]
            and hashes[f"pivot-577/dill-{j}.json"]
            == prev["hashes"][f"pivot-577/dill-{j}.json"]
            and v["prior"] == prior_job["prior"]
            and v["weights"] == prior_job["weights"]
            and len(v["rows"]) == 16,
            "native",
        )
        if j == 0:
            library, seal = v["library"], v["seal"]
            check(
                library["prior"] == v["prior"]
                and library["numbers"] == 8
                and library["donors"] == 1536
                and library["source"] == p.old.old.spec()
                and prev["seal"] == seal == p.SEAL
                and prev["library"] == library,
                "bank",
            )
        check(library == v["library"] and seal == v["seal"], "same frozen bank")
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
            check(len(bytes.fromhex(t["cube"])) == 32, "cube digest")
            seals.add(t["cube"])
            alt = v["rows"][i ^ 1]
            parent.prior.numbers(row["coords"], (7, 64, 4))
            for letter in "DB":
                arr = parent.prior.numbers(row["factors"][letter], (64, 4, 2))
                check(
                    np.array_equal(arr[:, [2, 3, 0, 1]], alt["factors"][letter]),
                    "paired factors",
                )
            check(row["host"] == alt["peer"], "paired dose")
            scores = [row[k] for k in ("baseline", "start", "liveR")]
            arms = row["arms"]
            check(
                len(arms) == 5
                and all(set(a) == set(p.ARMS) for a in arms)
                and all(len(row[k]) == 2 for k in ("paths", "host", "peer")),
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
    check(len(seals) == 96, "unique states")
    return records, jobs, hashes, library, seal


def geometry(stats, keys):
    n = len(keys)
    anchors = list(range(7)) if n == 7 else [0, 0]
    gram = parent.prior.numbers([v["gram"] for v in stats], (3, n, 5, 5))
    actual = parent.prior.numbers([v["actual"] for v in stats], (3, n, 3))
    check(
        (actual[:, :, 1:] >= [0, 0]).all()
        and np.allclose(gram, gram.swapaxes(-1, -2), atol=1e-12, rtol=1e-12)
        and np.linalg.eigvalsh(gram).min() > -1e-9,
        "real gram",
    )
    norms = np.diagonal(gram, axis1=-2, axis2=-1).clip(min=0) ** 0.5
    report = {}
    for j, k in enumerate(keys):
        t = norms[:, j, 0:1]
        base = norms[:, anchors[j], 0:1]
        dot, power, err = actual[:, j].sum(0)
        denom = (power * np.square(t).sum()) ** 0.5
        row = {
            "alignment": float(dot / denom) if denom > 0 else None,
            "relative": float((err / power) ** 0.5) if power > 0 else None,
        }
        for family, (_, b, c) in GROUPS.items():
            ctrl = norms[:, j, [b, c]]
            if not ((base > 0).all() and (t > 0).all() and (ctrl > 0).all()):
                row[family] = {"matched": False, "zero": True}
                continue
            ratios = np.concatenate([ctrl / t, t / base], 1)
            cos = abs(gram[:, j, 0, [b, c]] / (ctrl * t))
            lo, hi, peak = map(float, (ratios.min(), ratios.max(), cos.max()))
            row[family] = {
                "low": lo,
                "high": hi,
                "cos": peak,
                "matched": lo >= 0.95
                and hi <= 1.05
                and (family == "peer" or peak <= 0.05),
            }
        report[k] = row
    return report


def effects(scores, start):
    d = {k: scores[k] - start for k in p.WRITES}
    d.update({k: scores[k + "D"] - scores[k + "B"] for k in p.SWAPS})
    d.update({k: d[x] - d[y] for k, (x, y) in p.DIFS.items()})
    return d


def needs(name):
    out = set()
    for k in p.DIFS.get(name, (name,)):
        if k in p.WRITES:
            out.add(k)
        else:
            out.update(("hostD", "hostB"))
            if k in ("gate", "up", "both"):
                out.update(("peerD", "peerB"))
    return out


def shares(coords):
    # 7 x 96 x 4. Linear projection after all nonlinear input operations.
    power = np.square(coords[-1]).sum()
    check(power > 0, "full displacement")
    v = np.r_[0.0, (coords * coords[-1]).sum((1, 2)) / power]
    out = {}
    for bit, name in [(4, "A"), (2, "M"), (1, "T")]:
        out[name] = float(
            sum(
                (v[i | bit] - v[i]) * (1 / 6 if i.bit_count() == 1 else 1 / 3)
                for i in range(8)
                if not i & bit
            )
        )
    check(abs(sum(out.values()) - 1) < 1e-10, "additive shares")
    return out


def product(x, y):
    # Exact BF16 product in FP32, then round the significand to nearest even.
    bits = np.asarray(x * y, dtype=np.float32).view(np.uint32)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32).astype(float)


def products(factors):
    def read(k):
        g, u, h, v = factors[k].transpose(1, 0, 2)
        return np.stack([product(g, u), product(h, u), product(g, v), product(h, v)])

    change = read("D") - read("B")
    return {
        k: {
            "mean": v.mean(0).tolist(),
            "pos": (v > 0).sum(0).tolist(),
            "neg": (v < 0).sum(0).tolist(),
        }
        for k, v in zip(("own", "gate", "up", "both"), change, strict=True)
    }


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

    native, start, prior = map(measure, ("baseline", "start", "liveR"))
    data, frame = {}, {}
    for z, code in enumerate(p.GROUPING[i // 4 % 2]):
        n = native[:, z]
        left = start[:, z]
        margin = n[:, 3].reshape(4, 24)
        wins = (margin > 0).sum(1)
        eligible = bool(
            wins.sum() >= 80 and wins.min() >= 17 and margin.mean(1).min() > 0
        )
        u = parent.geometry([r["geometry"][z] for r in logs])
        gates, moves = {}, {}
        geo = geometry([row["paths"][z] for row in rows], p.WRITES)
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
        for name, arr in effects(scores, left[:, None]).items():
            for family, idx in GROUPS.items():
                tag = f"{code}_{family}_{name}"
                gates[tag] = (
                    eligible
                    and u["matched"]
                    and all(geo[k][family]["matched"] for k in needs(name))
                )
                for j, field in enumerate(p.FIELDS):
                    data[tag + "." + field] = arr[:, idx, j]
        coords = np.concatenate([np.array(r["coords"])[:, z::2] for r in rows], axis=1)
        fac = {
            k: np.concatenate([np.array(r["factors"][k])[z::2] for r in rows])
            for k in "DB"
        }
        frame[code] = {
            "eligible": eligible,
            "wins": wins.tolist(),
            "U": u,
            "value": (n - left).mean(0).tolist(),
            "live": (n - prior[:, z]).mean(0).tolist(),
            "shares": shares(coords),
            "products": products(fac),
            "gates": gates,
            "diagnostics": geo,
            "moves": moves,
        }
    return data, frame


def decide(v, c):
    def ok(name, sign=-1):
        return all(v[f"{c}_{fam}_{name}.B"] == sign for fam in GROUPS)

    def changes(k):
        return ok("own") and ok(k, 1) and ok(k + "Only", 1)

    return {
        "paths": {
            letter: ok("111") and ok(code) and ok("need" + letter)
            for letter, code in zip("AMT", ("100", "010", "001"), strict=True)
        },
        "full": ok("full"),
        "own": ok("own"),
        "switch": {
            k: changes(k)
            for k in ("gate", "up", "both", "outer", "gain", "scale", "late")
        },
        "gateConditional": changes("gate") and ok("extraGate", 1),
        "upConditional": changes("up") and ok("extraUp", 1),
    }


def main(root=p.ROOT):
    records, jobs, hashes, library, seal = load(root)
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
