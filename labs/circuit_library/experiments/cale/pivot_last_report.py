"""Rebuild paired full-vocabulary decisions and audit per-layer output repairs."""

import json
import sys
from collections import Counter
from functools import partial

import numpy as np

from experiments.cale import pivot_last as p
from experiments.cale import pivot_pair_report as base
from experiments.cale import trio_stats
from experiments.cale.causal_stats import check


def audit(raw, spec):
    a = np.asarray([r["geometry"] for r in raw], float)
    check(
        a.shape == (96, 2, 4, 3) and np.isfinite(a).all() and (a[..., :2] >= 0).all(),
        "geometry",
    )
    check(
        (a[..., 0] == a[..., :1, 0]).all() and (a[:, :, 2:, 2] == 0).all(),
        "norm identity",
    )
    layers = list(spec.steps)
    check(all([q[0] for q in r["reads"]] == layers for r in raw), "hook coverage")
    data = np.asarray([[q[1:] for q in r["reads"]] for r in raw], float)
    check(
        data.shape == (96, len(layers), 2, 2)
        and np.isfinite(data).all()
        and (data >= 0).all(),
        "reader norms",
    )
    out = []
    for t in range(2):
        size, ratio, cos = np.moveaxis(a[:, t], -1, 0)
        fail = (size <= 0) | (np.abs(ratio - 1) > 0.03) | (np.abs(cos) >= 0.03)
        changed = data[:, :, 0, t] > 0
        damage = [
            int(changed[:, [spec.steps[i] == g for i in layers]].any(1).sum())
            for g in range(3)
        ]
        out.append(
            {
                "geometry": {
                    "min_norm": float(size.min()),
                    "range": [float(ratio.min()), float(ratio.max())],
                    "max_cos": float(np.abs(cos).max()),
                    "failures": np.flatnonzero(fail.any(1)).tolist(),
                },
                "affected_before_repair": damage,
                "layers": {
                    str(i): {
                        "changed": int(changed[:, j].sum()),
                        "mean_cut": float(data[:, j, 0, t].mean()),
                        "mean_open_closed": float(data[:, j, 1, t].mean()),
                    }
                    for j, i in enumerate(layers)
                },
                "pass": not fail.any() and min(damage) == 96,
            }
        )
    return out


def verdict(gates, tests, diagnostics, key):
    check(len(tests) == 128, "family")
    names = (
        ("early", "late", "drop.early")
        if key == "last"
        else ("late", "drop.late", "early.dominant")
    )
    decision = {}
    for l in "AB":
        for t in range(2):

            def ok(name, l=l, t=t):
                return all(
                    tests[f"{l}.{name}.{t}.{m}"]["pass"] for m in p.timing.METRICS
                )

            native = gates[l]["pass"]
            source = (
                native
                and diagnostics[l][t]["pass"]
                and all(ok(k) for k in ("anchor", "control", "second", "specific"))
            )
            valid = source and (key != "last" or ok("early"))
            d = {"source": source, "native": native and ok("native")}
            for name in names:
                d[name] = source and ok(name)
            for name in ("sender", "middle"):
                d[name] = valid and ok(name)
            for g in range(3):
                d[f"solo.{g}"] = valid and ok(f"solo.{g}")
                d[f"drop.{g}"] = valid and ok(f"drop.{g}")
                d[f"both.{g}"] = d[f"solo.{g}"] and d[f"drop.{g}"]
            decision.update({f"{l}.{k}.{t}": val for k, val in d.items()})
    return decision


def cases(x, t, key):
    y = {k: q["other"][:, t].astype(bool) for k, q in x.items()}
    original = x["clean"]["native"][:, t].astype(bool)
    common = original & ~y["first"] & y["pair"]
    for s in ("prev", "next", "plus", "minus"):
        common &= ~y[s]
    early = "111" if key == "last" else "100"

    def cross(a, b):
        return {
            label: int(
                (
                    common & (y[a] == (label[0] == "1")) & (y[b] == (label[1] == "1"))
                ).sum()
            )
            for label in ("00", "01", "10", "11")
        }

    return {
        "controlled": int(common.sum()),
        "early_late": cross(early, "late"),
        "sender_middle": cross("sender", "middle"),
        "masks": dict(
            sorted(
                Counter(
                    "".join(str(int(y[k][i])) for k in p.BITS)
                    for i in np.flatnonzero(common)
                ).items()
            )
        ),
        "within_item": [
            int(
                (
                    common
                    & y["111"]
                    & y[solo]
                    & ~y[f"{7 - int(solo, 2):03b}"]
                    & y[p.REPAIRS[g]]
                ).sum()
            )
            for g, solo in enumerate(("100", "010", "001"))
        ],
    }


def grade(x, diagnostics, key):
    gates = {l: base.gate(v["clean"]) for l, v in x.items()}
    tests = trio_stats.evaluate(p.terms(key, x))
    return {
        "gate": gates,
        "audit": diagnostics,
        "tests": tests,
        "verdict": verdict(gates, tests, diagnostics, key),
        "scores": {l: base.rr.summarize(d) for l, d in x.items()},
        "joint": {l: [cases(d, t, key) for t in range(2)] for l, d in x.items()},
    }


def main(key, root=p.ROOT):
    spec = p.Study(key)
    return base.assemble(
        root, spec, key, partial(audit, spec=spec), partial(grade, key=key)
    )


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1]), indent=2, allow_nan=False))
