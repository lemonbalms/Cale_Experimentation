"""Separate aligned and quadratic changes per stream and measure replay precision."""

import json
from collections import defaultdict

import numpy as np

from experiments.cale import pivot_beech_effects as paired
from experiments.cale import pivot_cocoa as p
from experiments.cale import pivot_cocoa_data as data
from experiments.cale.causal_stats import check
from experiments.cale.pivot_guava_data import verify_mapping
from experiments.cale.pivot_guava_report import accuracy, combine
from experiments.cale.pivot_peach_report import draws

INDEX = {k: i for i, k in enumerate(p.EFFECTS)}
ERRORS = {
    f"{a}_vs_{b}.{k}": (p.METHODS.index(a), p.METHODS.index(b), t)
    for a, b in p.ERROR_PAIRS
    for t, k in enumerate(p.TARGETS)
}
TESTS = (*p.EFFECTS, *ERRORS)
OBSERVED = [INDEX[t] for t in p.TARGETS]
FIELDS = (*data.VIEWS, "forecast", "delta", "scale")


def contrasts(grid):
    x = {
        k: sum(w * grid[..., i] for i, w in terms.items())
        for k, terms in p.EFFECTS.items()
    }
    check(
        np.allclose(x["frozen"] + x["update"], x["live"], rtol=0, atol=1e-10), "total"
    )
    for label in p.GROUPS:
        check(
            np.allclose(
                x["direct"],
                x["drop_dot" + label] + x["remaining" + label],
                atol=1e-10,
                rtol=0,
            ),
            "term undo",
        )
    check(
        np.allclose(x["joint"] + x["solo3"], x["pair_vs_0"], atol=1e-10, rtol=0),
        "nonadditivity",
    )
    return np.stack(list(x.values()), axis=-1)


def analyze(bank, baseline):
    verify_mapping(bank)
    points, geo = {}, {}
    for cue, z in bank.items():
        for name, item in z.items():
            tag = cue + "." + name
            turn = data.prior.turns.turns(item["gram"])["group"]
            scales = data.prior.turns.turns(item["streams"])["group"]
            geo[tag] = {
                "total": turn,
                "streams": scales,
                "matched": turn["matched"] and scales["matched"],
            }
            norms = item["norms"]
            points[tag] = {
                **{k: contrasts(item[k]) for k in data.VIEWS},
                "ok": bool(baseline[cue]["eligible"] and geo[tag]["matched"]),
                "forecast": item["forecast"],
                "delta": norms[..., 4] - norms[..., 3],
                "scale": norms[..., 5:11],
            }
    cells = [points[k] for k in ("last.own", "last.cross", "first.cross", "first.own")]
    for name, w in p.CUES.items():
        points["cue." + name] = combine(cells, w)
    for key in FIELDS:
        check(
            np.allclose(
                points["cue.context_last"][key] - points["cue.context_first"][key],
                points["cue.interaction"][key],
                atol=1e-10,
                rtol=1e-12,
            ),
            "cue interaction",
        )
    return points, geo


def signed(rec, j):
    x = rec["rows"][:, j]
    tests = {
        k: paired.contrasts(
            x[:, n], {s: rec[s][:, j, n] for s in p.NULLS}, rec["ok"], p.FAMILY
        )
        for k, n in INDEX.items()
    }
    # Positive means the second method improved paired absolute error.
    err = abs(rec["forecast"][:, j] - x[:, None, OBSERVED])
    for key, (a, b, t) in ERRORS.items():
        tests[key] = paired.contrasts(
            err[:, a, t] - err[:, b, t], {}, rec["ok"], p.FAMILY
        )
    return tests


def behavior(rows):
    out = {}
    src = np.concatenate([r["native"]["source"] for r in rows])
    for k in p.BEHAVIOR:
        y = np.concatenate([r["native"][k] for r in rows])
        check(y.shape == (384, 3), "native read")
        out[k] = {
            "correct": int(y[:, 0].sum()),
            "strict": int((y[:, 1] > 0).sum()),
            "ties": int((y[:, 1] == 0).sum()),
            "lost": int((src[:, 0] > y[:, 0]).sum()),
            "gained": int((src[:, 0] < y[:, 0]).sum()),
            "margin": float(y[:, 1].mean()),
            "gap": float(y[:, 2].mean()),
            "gap_change": float((y[:, 2] - src[:, 2]).mean()),
        }
    return out


def describe(rows):
    def collect(k):
        return np.concatenate([z[k] for z in rows])

    y, pred, delta, scale = map(collect, ("rows", "forecast", "delta", "scale"))
    check(y.shape == (384, len(p.EFFECTS)) and pred.shape == (384, 6, 3), "shapes")
    means = y.reshape(4, 96, -1).mean(0)
    low, high = np.quantile(draws(p.SEED) @ means / 96, [0.025, 0.975], axis=0)
    intervals = {
        k: [float(m.mean()), float(a), float(b)]
        for k, m, a, b in zip(p.EFFECTS, means.T, low, high, strict=True)
    }
    signals = {
        k: {
            name: accuracy(y[:, INDEX[k]], pred[:, m, t])
            for m, name in enumerate(p.METHODS)
        }
        for t, k in enumerate(p.TARGETS)
    }
    rms = [
        {
            name: accuracy(delta[:, i], scale[:, i, j])
            for j, name in enumerate(p.METHODS)
        }
        for i in range(4)
    ]
    out = {"intervals": intervals, "signals": signals, "inverse": rms}
    if "misses" in rows[0]:
        x = collect("misses")
        out["states_exact"] = (x == 0).sum(0).tolist()
        out["both_exact"] = [
            int(np.all(z == 0, axis=1).sum()) for z in np.split(x, 6, axis=1)
        ]
        out["coordinate_misses"] = x.sum(0).astype(int).tolist()
    if "native" in rows[0]:
        out["behavior"] = behavior(rows)
    return out


def main(root=p.ROOT):
    jobs, meta = data.load(root)
    groups, checks, frames, by_case = defaultdict(list), {}, {}, defaultdict(list)
    n = 0
    for i in range(0, 32, 2):
        panel = p.PANELS[i // 8]
        label = ".".join(p.FRAMES[i % 8][:2])
        for g in p.CHANNELS:
            base = {
                q: data.prior.context(jobs, j, g, plan=p, edges=())[1]["baseline"]
                for j, q in ((i, "first"), (i + 1, "last"))
            }
            for mat in p.MATRICES:
                bank = {
                    q: {s: data.extract(jobs, j, g, mat, s) for s in p.SOURCES}
                    for j, q in ((i, "first"), (i + 1, "last"))
                }
                native = {
                    q: data.behavior(jobs, j, g, mat)
                    for j, q in ((i, "first"), (i + 1, "last"))
                }
                pts, geo = analyze(bank, base)
                prefix = f"{panel}.{label}.{g}.{mat}"
                checks[prefix] = {"baseline": base, "geo": geo}
                for name, rec in pts.items():
                    cue, origin = name.split(".")
                    for j, c in enumerate(panel[:2]):
                        tag = f"{c}.{g}.{mat}.{name}"
                        block = {
                            k: rec[k][:, j]
                            for k in ("rows", "forecast", "delta", "scale")
                        }
                        if cue != "cue":
                            block["misses"] = bank[cue][origin]["misses"][:, j]
                        if origin == "own":
                            block["native"] = {
                                k: x[:, j] for k, x in native[cue].items()
                            }
                        groups[panel + "." + tag].append(block)
                        v = signed(rec, j)
                        frames[f"{prefix}.{c}.{name}"] = v
                        by_case[tag].append(v)
                        n += sum(len(trial["tests"]) for trial in v.values())
    check(
        n == p.TAILS <= p.FAMILY
        and len(groups) == 320
        and all(len(v) == 8 for v in by_case.values()),
        "family",
    )
    counts = {
        tag: {
            s: {k: sum(v[k]["verdict"][s] for v in rows) for k in TESTS}
            for s in paired.DIRECTIONS
        }
        for tag, rows in by_case.items()
    }
    return {
        **meta,
        "count": n,
        "checks": checks,
        "frames": frames,
        "counts": counts,
        "panels": {tag: describe(rows) for tag, rows in groups.items()},
    }


if __name__ == "__main__":
    print(json.dumps(main(), allow_nan=False, separators=(",", ":")))
