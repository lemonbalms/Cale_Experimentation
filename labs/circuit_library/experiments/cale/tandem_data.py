"""Load sealed tandem results, conserving every baseline, control and failed case."""

import json
import sys

import numpy as np

from experiments.cale import lab_plan, preflight
from experiments.cale import lookup_report as r
from experiments.cale import tandem_plan as p
from experiments.cale.causal_stats import check

TRACE = ("in", "mix", "pre_moe", "expert_in", "route", "weights", "expert_out", "out")
KEYS = ["base"] + [k + end for k in p.ARMS for end in ("", ".fixed")]
REAL = [f"{d}.{u}.live" for d in p.MASKS for u in p.SITES]


def real_keys(spec):
    return [f"{d}.{u}.live" for d in spec.MASKS for u in spec.SITES]


def score_keys(spec):
    return ["base"] + [k + end for k in spec.ARMS for end in ("", ".fixed")]


def diagnostics(records, spec=p):
    values = np.array([[a["trace"][k] for a in records] for k in real_keys(spec)])
    check(
        values.shape == (6, len(records), len(TRACE))
        and np.isfinite(values).all()
        and (values >= 0).all()
        and not values[..., 0].any(),
        "trace entries",
    )
    first = np.argmax(values > 0, -1)
    counts = {k: int((first == i).sum()) for i, k in enumerate(TRACE) if i > 0}
    counts["equal"] = int((first == 0).sum())
    return {
        "first": counts,
        "max": dict(zip(TRACE, values.max((0, 1)).tolist(), strict=True)),
        "nonzero": dict(zip(TRACE, (values > 0).sum((0, 1)).tolist(), strict=True)),
        "batches": int(first.size),
    }


def validate(logs, spec=p):
    expected = {k[:-5] for k in real_keys(spec)}
    check(
        len(logs) == 64
        and all(
            set(log["trace"]) == set(real_keys(spec)) and set(log["norms"]) == expected
            for log in logs
        ),
        "diagnostic coverage",
    )
    errors = []
    for log in logs:
        q = log["norms"]
        for k in q:
            v = q[k]
            c = np.asarray(v["cos"])
            s = np.asarray(v["size"])
            check(
                c.shape == (2, 8)
                and s.shape == (8,)
                and np.isfinite(s).all()
                and np.all(s >= 0)
                and (abs(c) <= 1 + 1e-9).all()
                and 0 <= v["error"] <= 1e-9,
                "norm",
            )
            errors.append(v["error"])
        for d in spec.MASKS:
            a, b, ab = [np.array(q[f"{d}.{k}"]["size"]) ** 2 for k in spec.SITES]
            check(np.allclose(a + b, ab, rtol=1e-10, atol=1e-10), "nonorthogonal sites")
    return max(errors)


def half(seed, cut=None, spec=p):
    keys = score_keys(spec)
    folder = spec.ROOT / spec.SEEDS[seed]
    check(spec.verify(folder) == seed, "inputs")
    rows = spec.generate(seed) if hasattr(spec, "generate") else spec.m.p.generate(seed)
    native = np.full((1536, 4), np.nan)
    values = np.full((len(keys) if cut is not None else 1, 1536, 4), np.nan)
    info = []
    for j in range(3):
        ref = preflight.read(folder / f"plain-{j}.json")
        ids = [k for k, v in enumerate(rows) if v["block"] % 3 == j]
        order = [rows[k]["id"] for k in ids]
        check(
            len(ids) == 512
            and ref["seed"] == seed
            and ref["rules"] == spec.SIGNED[seed]
            and ref["rows"] == lab_plan.digest(rows)
            and lab_plan.digest(ref["input"]) == spec.INPUTS[seed]
            and set(order) == set(ref["scores"]),
            "native identity",
        )
        native[ids] = [ref["scores"][k] for k in order]
        meta = {"reference": lab_plan.digest(ref)}
        if cut is not None:
            trial = preflight.read(folder / f"trial-{cut}-{j}.json")
            check(
                trial["rules"] == spec.SIGNED[seed]
                and trial["reference"] == meta["reference"]
                and trial["seed"] == seed
                and trial["job"] == j
                and trial["cut"] == cut
                and trial["keys"] == keys
                and trial["ids"] == order
                and trial["diagnostic_order"] == list(TRACE),
                "wrong experiment",
            )
            v = np.asarray(trial["scores"])
            check(
                v.shape == (53, 512, 4) and np.array_equal(v[0], native[ids]),
                "baseline changed",
            )
            values[:, ids] = v
            periods = trial["seconds"]
            check(
                set(map(int, periods)) == set(range(cut + 1, 40))
                and all(
                    len(record) == 2 and min(record) >= 0 for record in periods.values()
                ),
                "timings",
            )
            if hasattr(spec, "source_gap"):
                meta["gap"] = [entry["gap"] for entry in trial["logs"]]
            meta.update(
                digest=lab_plan.digest(trial),
                max_error=validate(trial["logs"], spec),
                trace=diagnostics(trial["logs"], spec),
                elapsed=trial["elapsed"],
                time=np.sum(list(periods.values()), axis=0).tolist(),
            )
        else:
            values[0, ids] = native[ids]
        info.append(meta)
    check(np.isfinite(values).all(), "missing values")
    return rows, values, info


def gather(cohort, cut=None):
    a, b = [half(s, cut) for s in p.COHORTS[cohort]]
    rows = a[0] + b[0]
    check(len(rows) == len({r["id"] for r in rows}) == 3072, "cohort")
    y = tuple(
        np.concatenate(t) for t in zip(r.b.keys(a[0]), r.b.keys(b[0]), strict=True)
    )
    pred = p.predictions(rows)
    for key, t in zip(("target", "rival", "gold"), y, strict=True):
        check(np.array_equal(t.ravel(), pred[key]), "prediction alignment")
    x = np.concatenate([a[1], b[1]], axis=1).reshape(-1, *r.DIMS, 4)
    return dict(zip(KEYS[: len(x)], x, strict=True)), y, a[2] + b[2]


def native(group):
    scores, y, _ = gather(group)
    return r.native(r.b.features(scores["base"], y))


if __name__ == "__main__":
    baseline = {k: native(k) for k in p.COHORTS}
    for k, v in baseline.items():
        print(
            k,
            v["pass"],
            v["tracked"],
            v["min_tracked"],
            v["min_pairs"],
            v["correct"],
            v["ties"],
            file=sys.stderr,
        )
    print(json.dumps(baseline, indent=2, allow_nan=False))
