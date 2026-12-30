"""Frozen code transfers and within-string length-by-direction contrasts."""

import json

import numpy as np

from experiments.cale import pivot_anise_report as prior
from experiments.cale import pivot_dill as p
from experiments.cale.causal_stats import check

old, parent, GROUPS = prior.old, prior.parent, prior.GROUPS
TOKENS = [
    "89edfe24718720ca83c72649b8664dfcd9d4c1f17764103ddad85fa0b29ca18d",
    "62ec46e3c35b082c6dd86798dbb0b98d1d0e88ba26fdc4fb6982ffe58b1bc4b1",
    "480f00e9dad9406419852093418092a69f92e9f22a1303d20084c7cb687ac94c",
]
ANCHOR = (0, 3, 0, 3, 8, 8, 8, 8, 8, 8)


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

    spec = read("pivot-dill-inputs.json")
    prev = read("pivot-anise.json")
    check(
        spec == p.spec()
        and prev["spec"] == p.old.spec()
        and prev["tails"] == p.old.TAILS,
        "prior",
    )
    records, jobs = [], []
    seals = set()
    for j in range(3):
        name = f"pivot-573/trace-{j}.json"
        ref = read(name)
        trace = f"pivot-577/trace-{j}.json"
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
        v = read(f"pivot-577/dill-{j}.json")
        prior_job = read(f"pivot-573/anise-{j}.json")
        check(
            v["job"] == j
            and v["trace"] == hashes[trace]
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
                and library["source"] == p.old.spec(),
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
            vec = parent.prior.numbers(row["vectors"], (64, 3))
            check(
                (vec[:, :2] > 0).all()
                and (abs(vec[:, 2]) <= 1 + 1e-10).all()
                and np.allclose(
                    vec,
                    np.array(v["rows"][i ^ 1]["vectors"])[:, [1, 0, 2]],
                    rtol=1e-12,
                    atol=1e-12,
                ),
                "matched questions",
            )
            scores = [row[k] for k in ("baseline", "start", "liveR")]
            for op in p.OPS:
                arms = row[op]["arms"]
                check(
                    len(row[op]["diagnostics"]) == 2
                    and len(arms) == 5
                    and all(set(a) == set(p.ARMS) for a in arms),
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
    return records, jobs, hashes, library, seal


def geometry(stats):
    gram = parent.prior.numbers([v["gram"] for v in stats], (3, 10, 5, 5))
    actual = parent.prior.numbers([v["actual"] for v in stats], (3, 10, 3))
    check(
        (actual[:, :, 1:] >= [0, 0]).all()
        and np.allclose(gram, gram.swapaxes(-1, -2), atol=1e-12, rtol=1e-12)
        and np.linalg.eigvalsh(gram).min() > -1e-9,
        "real gram",
    )
    norms = np.diagonal(gram, axis1=-2, axis2=-1).clip(min=0) ** 0.5
    report = {}
    for j, k in enumerate(p.CELLS):
        t = norms[:, j, 0:1]
        base = norms[:, ANCHOR[j], 0:1]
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


PAIRS = {
    "dirX": ("xx", "yx"),
    "dirY": ("xy", "yy"),
    "lenX": ("xx", "xy"),
    "lenY": ("yx", "yy"),
    "diag": ("xx", "yy"),
    "first": ("Dfirst", "Bfirst"),
    "last": ("Dlast", "Blast"),
    "bank": ("libD", "libB"),
    "bypass": ("fixD", "fixB"),
}


def needs(k):
    if k in ("interaction", "domX", "domY"):
        return ("xx", "xy", "yx", "yy")
    if k in ("through", "bypass"):
        return PAIRS["bank"]
    return PAIRS.get(k, (k,))


def effects(changes):
    d = {k: changes[k] for k in p.CELLS}
    for k, (a, b) in PAIRS.items():
        d[k] = changes[a] - changes[b]
    d["through"] = d["bank"] - d["bypass"]
    d["interaction"] = d["dirX"] - d["dirY"]
    return d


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
    vec = (
        np.asarray([x["vectors"] for x in rows])
        .reshape(3, 32, 2, 3)
        .transpose(1, 0, 2, 3)
        .reshape(96, 2, 3)
    )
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
        gates, diagnostics, moves = {}, {}, {}
        for op in p.OPS:
            geo = geometry([row[op]["diagnostics"][z] for row in rows])
            diagnostics[op] = geo
            changes = {}
            for part in p.ARMS:
                actual = np.stack(
                    [measure(op, "arms", a, part)[:, z] for a in range(5)], 1
                )
                changes[part] = (
                    (actual - left[:, None])
                    if op == "add"
                    else (
                        (n[:, None] - actual) if op == "cut" else (actual - n[:, None])
                    )
                )
                flips = n[:, None, 2] - actual[:, :, 2]
                moves[op + "_" + part] = np.stack(
                    [(flips > 0).sum(0), (flips < 0).sum(0)], 1
                ).tolist()
            d = effects(changes)
            for name, arr in d.items():
                for family, idx in GROUPS.items():
                    tag = f"{code}_{family}_{op}_{name}"
                    gates[tag] = (
                        eligible
                        and u["matched"]
                        and all(geo[k][family]["matched"] for k in needs(name))
                    )
                    for j, field in enumerate(p.FIELDS):
                        data[tag + "." + field] = arr[:, idx, j]
            for side in ("X", "Y"):
                tag = f"{code}_length_{op}_dom{side}"
                gates[tag] = (
                    eligible
                    and u["matched"]
                    and all(
                        geo[k][family]["matched"]
                        for k in needs("dom" + side)
                        for family in GROUPS
                    )
                )
                for j, field in enumerate(p.FIELDS[:2]):
                    data[tag + "." + field] = np.stack(
                        [d[k][:, 0, j] for k in ("dir" + side, "lenX", "lenY")], 1
                    )
        frame[code] = {
            "eligible": eligible,
            "wins": wins.tolist(),
            "U": u,
            "value": (n - left).mean(0).tolist(),
            "live": (n - prior[:, z]).mean(0).tolist(),
            "vectors": vec[:, z].mean(0).tolist(),
            "gates": gates,
            "diagnostics": diagnostics,
            "moves": moves,
        }
    return data, frame


def decide(v, c):
    def ok(op, k, direction=-1):
        return all(v[f"{c}_{fam}_{op}_{k}.B"] == direction for fam in GROUPS)

    return {
        "reversal": all(ok("add", k) for k in ("xx", "xy", "dirX", "dirY"))
        and ok("add", "yx", 1)
        and ok("add", "yy", 1),
        "dominant": all(v[f"{c}_length_add_dom{side}.B"] == -1 for side in "XY"),
        "transfer": all(ok("add", k) for k in ("first", "last")),
        "portable": all(
            ok(op, k) for op in ("add", "native") for k in ("bank", "through")
        ),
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
