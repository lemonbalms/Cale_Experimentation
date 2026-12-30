"""Qualified paired analyses of preactivation transfer, blockade and cue exchange."""

import json

import numpy as np

from experiments.cale import pivot_anise_strata as strata
from experiments.cale.causal_stats import check

p, parent = strata.p, strata.parent
old = parent.old
PARTS = tuple(p.PARTS)
GROUPS = {"rot": [0, 1, 2], "peer": [0, 3, 4]}


def load(root):
    records, frozen = strata.freeze(root)
    hashes = frozen["hashes"].copy()

    def read(name):
        return parent.prior.read(root, name, hashes)

    lock = "pivot-573/strata.json"
    check(read(lock) == frozen, "strata")
    jobs = []
    for j, rec in enumerate(records):
        v = read(f"pivot-573/anise-{j}.json")
        prev = read(f"pivot-569/sumac-{j}.json")
        check(
            v["job"] == j
            and v["strata"] == hashes[lock]
            and v["prior"] == prev["bundle"]
            and v["weights"] == prev["weights"]
            and len(v["rows"]) == 24,
            "same weights",
        )
        for i, row in enumerate(v["rows"]):
            check(row["native"] == rec["rows"][i]["baseline"], "baseline")
            scores = [row[k] for k in ("native", "start", "liveR")]
            e = parent.prior.numbers(row["energy"], (64, 3))
            check(
                (e >= 0).all()
                and np.allclose(e[:, 0], e[:, 1:].sum(1), atol=1e-10, rtol=0),
                "Pythagoras",
            )
            for op in p.OPS:
                arms = row[op]["arms"]
                check(
                    len(row[op]["diagnostics"]) == 2
                    and len(arms) == 5
                    and all(set(a) == set(PARTS) | {"clamp"} for a in arms),
                    "layout",
                )
                scores.extend(z for a in arms for z in a.values())
            truth = strata.truth(i)[j::3].ravel()
            parent.check_scores(scores, truth)
            for tok in (33, 35):
                z = np.asarray(scores)[:, truth == tok]
                check(
                    np.array_equal(z[..., 4], z[..., tok - 32]), "score matches truth"
                )
        jobs.append(v["rows"])
    return records, jobs, hashes, frozen


def geometry(stats):
    grams = parent.prior.numbers([v["gram"] for v in stats], (3, 8, 5, 5))
    q = parent.prior.numbers([v["rounding"] for v in stats], (3, 8, 2))
    check(
        (q >= 0).all()
        and np.allclose(grams, grams.swapaxes(-1, -2), rtol=1e-12, atol=1e-12)
        and np.linalg.eigvalsh(grams).min() > -1e-9,
        "real interventions",
    )
    report = {}
    for j, k in enumerate(PARTS):
        g = grams[:, j]
        norms = np.diagonal(g, axis1=1, axis2=2).clip(min=0) ** 0.5
        mass, err = q[:, j].sum(0)
        d = {"relative": float((err / mass) ** 0.5) if mass > 0 else None}
        for family, (_, i, h) in GROUPS.items():
            y = norms[:, [i, h]]
            base = norms[:, 0:1]
            ok = (y > 0).all() and (base > 0).all()
            if not ok:
                d[family] = {"matched": False, "zero": True}
                continue
            rho = y / base
            cosine = abs(g[:, 0, [i, h]] / (base * y))
            low, high, peak = map(float, (rho.min(), rho.max(), cosine.max()))
            d[family] = {
                "low": low,
                "high": high,
                "cos": peak,
                "matched": low >= 0.95
                and high <= 1.05
                and (family == "peer" or peak <= 0.05),
            }
        report[k] = d
    return report


def depends(key):
    if key in ("through", "bypass", "half"):
        return ["span"]
    if key == "cue":
        return ["span", "other"]
    if key.startswith("pref"):
        return ["g" + key[-1], "u" + key[-1]]
    return [key]


def effects(changes, value):
    d = {k: changes[k] for k in PARTS}
    d["bypass"] = changes["clamp"]
    d["through"] = d["span"] - d["bypass"]
    d["cue"] = d["span"] - d["other"]
    for k in "ab":
        d["pref" + k] = d["g" + k] - d["u" + k]
    d["half"] = d["span"].copy()
    d["half"][:, 0] -= value / 2
    return d


def flips(native, treatment, subset):
    def counts(ids):
        delta = (native - treatment)[ids]
        return [int(sum(delta > 0)), int(sum(delta < 0))]

    return {"all": counts(slice(None)), "stress": counts(subset)}


def collect(rows, logs, i, selection):
    truth = strata.truth(i)

    def measure(*path):
        def get(o):
            for k in path:
                o = o[k]
            return o

        z = parent.interleave([get(row) for row in rows])
        for tok in (33, 35):
            mask = truth == tok
            check(
                np.array_equal(z[..., 4][mask], z[..., tok - 32][mask]), "paired truth"
            )
        return parent.metrics(z, truth)[..., [0, 2, 3, 4]]

    native, start, prior = map(measure, ("native", "start", "liveR"))
    energy = (
        np.stack([r["energy"] for r in rows])
        .reshape(3, 32, 2, 3)
        .transpose(1, 0, 2, 3)
        .reshape(96, 2, 3)
    )
    data, frame = {}, {}
    for z, code in enumerate(p.GROUPING[i // 4 % 3]):
        n = native[:, z]
        left = start[:, z]
        value = n - left
        mass = energy[:, z].sum(0)
        sub = selection[z]
        margin = n[:, 3].reshape(4, 24)
        wins = (margin > 0).sum(1)
        eligible = bool(
            wins.sum() >= 80 and wins.min() >= 17 and margin.mean(1).min() > 0
        )
        u = parent.geometry([r["geometry"][z] for r in logs])
        gates, diagnostics, stats = {}, {}, {}
        moves = {
            "start": flips(n[:, 2], left[:, 2], sub),
            "liveR": flips(n[:, 2], prior[:, z, 2], sub),
        }
        for op in p.OPS:
            geo = geometry([row[op]["diagnostics"][z] for row in rows])
            diagnostics[op] = geo
            changes = {}
            for part in (*PARTS, "clamp"):
                actual = np.stack(
                    [measure(op, "arms", a, part)[:, z] for a in range(5)], 1
                )
                changes[part] = (
                    (actual - left[:, None]) if op == "add" else (n[:, None] - actual)
                )
                moves[op + "_" + part] = [
                    flips(n[:, 2], actual[:, a, 2], sub) for a in range(5)
                ]
            for name, arr in effects(changes, value).items():
                stats[op + "_" + name] = arr[:, 0].mean(0).tolist()
                for family, idx in GROUPS.items():
                    tag = f"{code}_{family}_{op}_{name}"
                    gates[tag] = (
                        eligible
                        and u["matched"]
                        and all(geo[k][family]["matched"] for k in depends(name))
                    )
                    for j, field in enumerate(p.FIELDS):
                        data[tag + "." + field] = arr[:, idx, j]
        frame[code] = {
            "eligible": eligible,
            "wins": wins.tolist(),
            "stressWins": int(n[sub, 2].sum()),
            "maxStressLead": float(n[sub, 3].max()),
            "minLead": float(n[:, 3].min()),
            "energy": mass.tolist(),
            "share": float(mass[1] / mass[0]),
            "U": u,
            "value": value.mean(0).tolist(),
            "live": (n - prior[:, z]).mean(0).tolist(),
            "gates": gates,
            "diagnostics": diagnostics,
            "stats": stats,
            "moves": moves,
        }
    return data, frame


def majority(words):
    return {
        cue: {
            code: all(
                words[cue][f"{code}_{family}_{op}_{part}.B"] == -1
                for family in GROUPS
                for op in p.OPS
                for part in ("span", "through", "half")
            )
            for code in p.CODES
        }
        for cue in ("first", "last")
    }


def main(root=p.ROOT):
    records, jobs, hashes, frozen = load(root)
    check(p.FAMILY == old.p.FAMILY, "sign threshold")
    weights = old.draws(p.SEED)
    frames, trials, panels, words = {}, {}, {}, {}
    for panel in range(2):
        for w in ("copy", "report"):
            pair = []
            for cue in ("first", "last"):
                key = f"{panel + 1}.{cue}.{w}"
                out, frame = {}, {}
                for bound in range(3):
                    i = panel * 12 + bound * 4 + p.LABELS.index(w + "_" + cue)
                    v, f = collect(
                        [rows[i] for rows in jobs],
                        [j["rows"][i] for j in records],
                        i,
                        frozen["selected"][i],
                    )
                    out.update(v)
                    frame.update(f)
                gates = {k: q for x in frame.values() for k, q in x["gates"].items()}
                frames[key] = frame
                trials[key] = old.test_effects(out, gates, weights)
                pair.append((out, gates))
            first, last = pair
            out, gates = {}, {}
            for label, v in last[0].items():
                tag, field = label.split(".")
                if tag.split("_")[-1] in p.COMPARE and field in ("B", "gap"):
                    out[label] = v - first[0][label]
                    gates[tag] = first[1][tag] and last[1][tag]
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
        "tails": tails,
        "panels": panels,
        "words": words,
        "majority": majority(words),
        "passing": {k: sum(bool(s) for s in v.values()) for k, v in words.items()},
    }


if __name__ == "__main__":
    print(json.dumps(main(), allow_nan=False, separators=(",", ":")))
