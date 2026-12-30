"""Factorial mediator contrasts and reciprocal same-stem cue comparisons."""

import json
from collections import defaultdict
from functools import lru_cache

import numpy as np

from experiments.cale import pivot_beech_effects as paired
from experiments.cale import pivot_peach as p
from experiments.cale import pivot_peach_data as data
from experiments.cale.causal_stats import check
from experiments.cale.pivot_kiwi_report import fit


def contrasts(scores):
    z = scores[..., 1] - scores[..., 0]
    effects = {
        k: sum(a * z[..., m] for m, a in terms.items())
        for k, terms in p.EFFECTS.items()
    }
    for total, parts in (
        ("live", ("frozen", "update")),
        ("update", ("rms", "gate", "joint")),
        ("gate", ("gate_value", "gate_rms", "gate_joint")),
        ("update", ("rms_last", "gate")),
        ("update", ("gate_last", "rms")),
    ):
        check(
            np.allclose(
                effects[total], sum(effects[k] for k in parts), atol=1e-10, rtol=0
            ),
            "factor closure",
        )
    return np.stack(list(effects.values()), axis=-1)


def compare(items, coeff):
    check(len(items) == len(coeff) and any(coeff), "comparison")
    pairs = [(v, c) for v, c in zip(items, coeff, strict=True) if c]
    return {
        **{k: sum(w * v[k] for v, w in pairs) for k in data.VIEWS},
        "ok": all(v["ok"] for v, _ in pairs),
    }


def analyze(bank, baseline):
    data.verify_mapping(bank)
    points = {}
    geo = {}
    for cue in ("first", "last"):
        z = bank[cue]
        for name, entry in z.items():
            tag = cue + "." + name
            turn = data.prior.turns.turns(entry["gram"])["group"]
            geo[tag] = turn
            points[tag] = {
                **{key: contrasts(entry[key]) for key in data.VIEWS},
                "ok": bool(baseline[cue]["eligible"] and turn["matched"]),
            }
        points[cue + ".own_minus_opposite"] = compare(
            [points[cue + "." + s] for s in ("own", "opposite")], (1, -1)
        )
    cells = [points[k] for k in ("last.own", "last.cross", "first.cross", "first.own")]
    for name, w in p.CUES.items():
        points["cue." + name] = compare(cells, w)
    for k in data.VIEWS:
        check(
            np.allclose(
                points["cue.context_last"][k] - points["cue.context_first"][k],
                points["cue.interaction"][k],
                atol=1e-10,
                rtol=0,
            ),
            "cue closure",
        )
    return points, geo


def signed(rec, j):
    x = rec["rows"][:, j]
    return {
        k: paired.contrasts(
            x[:, n], {s: rec[s][:, j, n] for s in p.NULLS}, rec["ok"], p.FAMILY
        )
        for n, k in enumerate(p.EFFECTS)
    }


def rms(x):
    return float(np.sqrt(np.mean(x * x)))


@lru_cache(maxsize=1)
def draws(seed):
    rng = np.random.default_rng(seed)
    sample = rng.multinomial(96, np.full(96, 1 / 96), size=10000)
    sample.setflags(write=False)
    return sample


def describe(rows):
    y = np.vstack([z["rows"] for z in rows])
    ideal = np.vstack([z["precise"] for z in rows])
    check(y.shape == (384, len(p.EFFECTS)), "all wordings")
    # All comparisons share exactly the same resampled stem indices.
    means = y.reshape(4, 96, -1).mean(0)
    low, high = np.quantile(draws(p.SEED) @ means / 96, [0.025, 0.975], axis=0)
    intervals = {
        k: [float(m.mean()), float(a), float(b)]
        for k, m, a, b in zip(p.EFFECTS, means.T, low, high, strict=True)
    }
    return {
        "intervals": intervals,
        "precise": dict(zip(p.EFFECTS, ideal.mean(0).tolist(), strict=True)),
        "rms": {k: rms(y[:, j]) for j, k in enumerate(p.EFFECTS)},
        "blend_difference": {
            k: rms(y[:, j] - ideal[:, j]) for j, k in enumerate(p.EFFECTS)
        },
    }


def calibration(rows):
    y = np.vstack([z["rows"] for z in rows])
    pred = np.concatenate([z["prediction"] for z in rows])
    scalar = np.concatenate([z["step"] for z in rows])
    v = dict(zip(p.EFFECTS, y.T, strict=True))
    # All partial corrections below use *observed* mediator changes.
    # A low remaining error measures closure, not blind predictive power.
    return {
        "frozen": fit(v["frozen"], pred),
        "live": fit(v["live"], pred),
        "with_rms": fit(v["live"], pred + v["rms"]),
        "with_gate": fit(v["live"], pred + v["gate"]),
        "with_both": fit(v["live"], pred + v["update"]),
        "opposing": int((v["frozen"] * v["update"] < 0).sum()),
        "flip": int((v["frozen"] * v["live"] < 0).sum()),
        "unchanged": int((scalar == 0).sum()),
        "step_rms": rms(scalar),
        "step_mean": float(scalar.mean()),
        "error_rms": rms(v["live"] - pred),
        "corrected_rms": rms(v["frozen"] - pred),
    }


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
                pts, geo = analyze(bank, base)
                prefix = f"{panel}.{label}.{g}.{mat}"
                checks[prefix] = {"baseline": base, "geo": geo}
                for name, rec in pts.items():
                    cue, origin = name.split(".")
                    for j, c in enumerate(panel[:2]):
                        tag = f"{c}.{g}.{mat}.{name}"
                        z = {k: rec[k][:, j] for k in ("rows", "precise")}
                        if origin in p.SOURCES:
                            u = bank[cue][origin]
                            z["prediction"] = u["prediction"][:, j]
                            z["step"] = u["values"][:, j, 1] - u["values"][:, j, 0]
                        groups[panel + "." + tag].append(z)
                        if origin == "foreign":
                            continue
                        v = signed(rec, j)
                        frames[f"{prefix}.{c}.{name}"] = v
                        by_case[tag].append(v)
                        n += sum(len(trial["tests"]) for trial in v.values())
    check(
        n == 139776 <= p.FAMILY
        and len(groups) == 512
        and all(len(v) == 8 for v in by_case.values()),
        "family",
    )
    counts = {
        tag: {
            s: {k: sum(v[k]["verdict"][s] for v in rows) for k in p.EFFECTS}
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
        "calibration": {
            tag: calibration(rows) for tag, rows in groups.items() if "step" in rows[0]
        },
    }


if __name__ == "__main__":
    print(json.dumps(main(), allow_nan=False, separators=(",", ":")))
