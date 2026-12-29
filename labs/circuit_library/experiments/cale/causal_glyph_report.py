"""Score trial effects and crossed-layout tests from the four raw logits."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from experiments.cale import causal_glyph as g
from experiments.cale import causal_phrases_report as old
from experiments.cale import causal_reglyph as rg
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

FROZEN = {
    280199: "e40e895a7fbff33f685c57b73f7cbdf6050d49034a0dd6cae78268221a6ee567",
    280200: "5be22ab469f9fce752856396acc09271538a2e14fb24b79c3d98cbf943692d55",
}
DIMS = (48, 2, 2, 2, 2)
METRICS = ("score", "choice")
PREF = ("", "_rot1", "_rot2")


def read(folder, m, hashes=FROZEN):
    rows, z, edits = old.raw(folder, m, hashes[m.SEED])
    for k, v in m.RULES["restore"]:
        check(z[k] == z[v], "score restore")
    for i, r in enumerate(rows):
        check(
            (r["block"], r["frame"], r["ending"], r["layout"], r["suffix"])
            == (i // 16, m.FRAMES[(i // 8) % 2], (i // 4) % 2, (i // 2) % 2, i % 2),
            "row order",
        )
    records = [preflight.read(folder / f"part-{n}.json") for n in range(3)]
    x = {
        k: np.array([s[r["id"]] for r in rows]).reshape(*DIMS, 4) for k, s in z.items()
    }
    check(all(np.isfinite(y).all() for y in x.values()), "nonfinite logits")
    cand = np.array([[r["mirror"], r["gold"]] for r in rows]).reshape(*DIMS, 2)
    return rows, x, cand, records, edits


def geometry(rows, records, p=g):
    indices = {r["id"]: i for i, r in enumerate(rows)}
    by_id = {}
    for part in records:
        for t in part["diagnostics"]:
            check(t["reduction"] and t["head"] == p.HEAD["sha"], "head or overlap")
            for i, rid in enumerate(t["ids"]):
                check(
                    t["ids"][i ^ 2] == rows[indices[rid] ^ 2]["id"],
                    "cross layout",
                )
                obs = {}
                for a, start in (("", "base"), ("r", "via")):
                    q = t["split"][start]
                    for key in ("join_error", "orthogonality"):
                        check(0 <= q[key][i] < 1e-9, "split precision")
                    n = q["norm"][i]
                    check(n > 0, "norm")
                    for k in p.SPLITS:
                        raw, actual, cos, error, parallel = [
                            q[k][field][i]
                            for field in (
                                "length",
                                "actual",
                                "cos",
                                "roundoff",
                                "parallel",
                            )
                        ]
                        check(
                            abs(actual - t["edits"][a + k]["size"][i]) < 1e-9
                            and abs(cos) <= 1 + 1e-9
                            and 0 <= parallel <= actual + 1e-9,
                            "displacement",
                        )
                        check(
                            abs(raw**2 + actual**2 - 2 * raw * actual * cos - error**2)
                            < 1e-7,
                            "roundoff",
                        )
                        obs[a + k] = [raw / n, actual / n, cos, error / n, parallel / n]
                    check(
                        abs(obs[a + "code"][0] ** 2 + obs[a + "rest"][0] ** 2 - 1)
                        < 1e-9,
                        "energy",
                    )
                by_id[rid] = obs
    geom = []
    for j in range(2):
        trial = {}
        for k in next(iter(by_id.values())):
            v = np.array([by_id[r["id"]][k] for r in rows if r["frame"] == p.FRAMES[j]])
            trial[k] = {
                "raw_fraction": float(v[:, 0].mean()),
                "mean_energy": float(np.mean(v[:, 0] ** 2)),
                "actual_fraction": float(v[:, 1].mean()),
                "min_cos": float(v[:, 2].min()),
                "mean_cos": float(v[:, 2].mean()),
                "roundoff": float(v[:, 3].mean()),
                "actual_in_code": float(v[:, 4].mean()),
                "zero": int(np.sum(v[:, 1] == 0)),
            }
        geom.append(trial)
    return geom


def winner(x):
    win = x == x.max(-1, keepdims=True)
    return np.where(win.sum(-1) == 1, win.argmax(-1), 4)


def values(x, cand, metric):
    def view(v, options):
        if metric == "choice":
            v = (winner(v)[..., None] == np.arange(4)).astype(float)
        z = np.take_along_axis(v, options, -1)
        return z[..., 1] - z[..., 0]

    return {k: view(v, cand) for k, v in x.items()}, {
        k: view(v, np.flip(cand, axis=3)) for k, v in x.items()
    }


def origin(k, p=g):
    return "via" if k == "cut" or k in {"r" + v for v in p.SPLITS} else "base"


def differences(v, d, p=g):
    out = {"native": [v["base"][..., 1] - v["base"][..., 0]]}
    for k in p.EDITS:
        start = origin(k, p)
        sign = np.array([1.0, -1.0]) * (1 if start == "base" else -1)
        out[k] = [sign * (v[k + s] - v[start]) for s in PREF]
        if k in ("cross", "rcross"):
            out[k.replace("cross", "donor")] = [
                sign * (d[k + s] - d[start]) for s in PREF
            ]
    for prefix in ("", "r"):
        for name, x, y in p.PAIRS:
            out[prefix + name] = [
                u - w for u, w in zip(out[prefix + x], out[prefix + y], strict=True)
            ]
    check(set(out) == set(p.TESTS), "all tests")
    return out


@lru_cache(maxsize=1)
def weights():
    rng = np.random.default_rng(291953)
    return (
        np.hstack(
            [
                np.apply_along_axis(
                    np.bincount, 1, rng.integers(0, 24, (100000, 24)), minlength=24
                )
                for _ in range(2)
            ]
        ).astype(float)
        / 48
    )


def adjusted(parts):
    return np.stack([parts[0]] + [parts[0] - np.abs(c) for c in parts[1:]], axis=-1)


def grade(diff, p=g):
    info = [{}, {}]
    tail = 0.025 / p.MULTIPLICITY
    for name, parts in diff.items():
        data = adjusted(parts)
        for j in (0, 1):
            col = data[:, j].reshape(48, -1)
            panels = np.stack([a.mean(0) for a in np.split(col, 2)])
            sampled = weights() @ col
            low, high = np.quantile(sampled, [tail, 1 - tail], axis=0)
            mean = col.mean(0)
            low = low.round(10)
            info[j][name] = {
                "panels": panels.round(10).tolist(),
                "bounds": np.stack([low, mean, high], axis=1).round(10).tolist(),
                "min_lower": float(low.min()),
                "min_mean": float(mean.min()),
                "pass": bool((panels > 0).all() and (low > 0).all()),
            }
    return info


def balanced(indices):
    return any(i <= 24 for i in indices) and any(i > 24 for i in indices)


def list_ids(mask):
    return (1 + np.flatnonzero(mask.reshape(48, -1).all(1))).tolist()


def select(w, j, p=g):
    base = w["base"][:, j]
    mate = base[..., ::-1]
    valid = (base != mate) & (base != 4) & (mate != 4)
    strict = {}
    for k in p.EDITS:
        start = origin(k, p)
        original = w[start][:, j]
        target = mate if start == "base" else base
        ok = (
            valid
            & (w[k][:, j] == target)
            & (original == (base if start == "base" else mate))
        )
        for s in PREF[1:]:
            ok &= w[k + s][:, j] == original
        strict[k] = list_ids(ok)
    return strict


def decide(t, p=g):
    yes = {k for k in p.TESTS if all(t[v][k]["pass"] for v in METRICS)}

    def pair(k):
        return {k, "r" + k} <= yes

    anchor = "native" in yes and pair("carry")
    local = {
        k: bool(anchor and all(pair(n) for n in spec)) for k, spec in p.LOCAL.items()
    }
    strict = t["strict"]
    claims = {}
    for name in p.PATHS:
        terms = {"via", "last", "cut", "carry", "rcarry", name, "r" + name}
        common = sorted(set.intersection(*(set(strict[x]) for x in terms)))
        full = sorted(set(common) & set(strict["all"]))
        path = bool(local[name] and terms | {"all"} <= yes and balanced(common))
        claims[name] = {
            "common": common,
            "with_all": full,
            "path": path,
            "full": path and balanced(full),
        }
    t.update(passes=sorted(yes), local=local, paths=claims)


def counts(winner_map, c, j):
    summary = {}
    for name, v in winner_map.items():
        a = v[:, j]
        summary[name] = {
            "correct": (a == c[:, j, ..., 1]).sum(0).tolist(),
            "first": int((a == c[:, j, ..., 0]).sum()),
            "last": int((a == c[:, j, ..., 1]).sum()),
            "tie": int((a == 4).sum()),
            "letter_histogram": np.bincount(a.ravel(), minlength=5).tolist(),
        }
    return summary


def report(folder, m, p=g, hashes=FROZEN, geometry_fn=geometry):
    rows, x, c, parts, edits = read(folder, m, hashes)
    geo = geometry_fn(rows, parts, p)
    w = {k: winner(v) for k, v in x.items()}
    tests = [{"strict": select(w, j, p), "counts": counts(w, c, j)} for j in range(2)]
    for key in METRICS:
        stats = grade(differences(*values(x, c, key), p), p)
        for t, s in zip(tests, stats, strict=True):
            t[key] = s
    for t in tests:
        decide(t, p)
    return {
        "name": m.NAME,
        "rules": hashes[m.SEED],
        "raw": [lab_plan.digest(rec) for rec in parts],
        "edits": edits,
        "geometry": geo,
        "tests": tests,
    }


if __name__ == "__main__":
    import sys

    m = {"glyph": g, "reglyph": rg}[sys.argv[1]]
    print(
        json.dumps(report(Path(__file__).parent / m.NAME, m), indent=2, allow_nan=False)
    )
