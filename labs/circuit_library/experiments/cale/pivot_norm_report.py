"""Audit matched immediate state writes and quantify recurrent prediction error."""

import json

import numpy as np

from experiments.cale import pivot_norm as p
from experiments.cale import pivot_state_report as s
from experiments.cale import trio_stats
from experiments.cale.causal_stats import check

base = s.base


def prediction(err):
    total, loss, naive = err.sum((0, 1))
    ratio = float((loss / total) ** 0.5) if total > 0 else None
    return {
        "energy": float(total),
        "relative": ratio,
        "naive": float((naive / total) ** 0.5) if total > 0 else None,
        "pass": bool(total > 0 and ratio <= 0.10 and loss < naive),
    }


def audit(raw):
    source, damage, dose, error = s.extract(raw, 3)
    check(
        damage.shape == (96, 6, 7, 2)
        and dose.shape == (96, 6, 2, 2, 2, 6)
        and error.shape == (96, 6, 6, 2, 3),
        "state dimensions",
    )
    check(
        (error >= 0).all()
        and (dose[..., [0, 1, 2, 4]] >= 0).all()
        and (abs(dose[..., [3, 5]]) <= 1.000001).all(),
        "error or angle",
    )
    out = []
    for t in range(2):
        n = (damage[:, :, :, t] > 0).any(1).sum(0)
        record = {"source": s.source_ok(source[:, t]), "affected": n.tolist()}
        for pos, context in enumerate(p.BASE):
            a = dose[:, :, pos, t]
            locations = {}
            for i, label in enumerate(("three", "two")):
                g = a[:, :, i]
                bad = (
                    (g[..., 0] <= 0)
                    | (g[..., 1] <= 0)
                    | (abs(g[..., 2] - 1) > 0.03)
                    | (abs(g[..., 4] - 1) > 0.03)
                    | (abs(g[..., 5]) >= 0.03)
                )
                locations[label] = {
                    "norm": s.span(g[..., 0]),
                    "move": s.span(g[..., 2]),
                    "rotate": s.span(g[..., 4]),
                    "move_cos": float(g[..., 3].mean()),
                    "rotate_abs": float(abs(g[..., 5]).max()),
                    "failed": np.flatnonzero(bad.any(1)).tolist(),
                    "pass": not bad.any(),
                }
            for j, dest in enumerate(p.DEST):
                idx = pos * 3 + j
                needed = list(locations) if dest == "both" else [dest]
                ok = all(locations[k]["pass"] for k in needed) and n[idx] == 96
                record[context + "." + dest] = {
                    "geometry": {k: locations[k] for k in needed},
                    "prediction": prediction(error[:, :, idx, t]),
                    "pass": bool(ok and (not pos or n[-1] == 96)),
                }
        out.append(record)
    return out


def terms(x):
    tests = {}
    for l, row in x.items():
        for t in (0, 1):
            for metric, k in s.value.METRICS.items():
                unit = s.source(row, t, metric)
                for name, context, field, sign in (
                    ("gain", "induced", k, 1),
                    ("loss", "native", "native" if metric == "wins" else "gap", -1),
                    ("switch", "native", k, 1),
                ):

                    def score(tag, sign=sign, row=row, field=field, t=t):
                        return row[tag][field][:, t] * sign

                    baseline = score(p.BASE[context])
                    for dest in p.DEST:
                        key = name + "." + dest
                        actual, moved, rotation = (
                            score(f"{context}.{dest}.{e}") for e in p.EDITS
                        )
                        unit[key] = (actual - baseline, 0)
                        unit[key + ".specific"] = (
                            actual - np.maximum(moved, rotation),
                            0,
                        )
                    for dest, other in (("three", "two"), ("two", "three")):
                        unit[name + "." + dest + ".drop"] = (
                            score(context + ".both.actual")
                            - score(context + "." + other + ".actual"),
                            0,
                        )
                tests.update(
                    {f"{l}.{label}.{t}.{metric}": z for label, z in unit.items()}
                )
    check(len(tests) == 224, "norm comparisons")
    return tests


def verdict(gates, tests, audits):
    out = {}
    for l in "AB":
        for t in (0, 1):
            a = audits[l][t]
            native = gates[l]["pass"]
            source = native and a["source"] and s.passes(tests, l, t, *s.value.SOURCE)
            d = {"source": source}
            for dest in p.DEST:
                for context in p.BASE:
                    tag = context + "." + dest
                    d["predict." + tag] = a[tag]["prediction"]["pass"]
                for label in ("gain", "loss", "switch"):
                    tag = label + "." + dest
                    ctx = "induced" if label == "gain" else "native"
                    ok = (source if label == "gain" else native) and a[
                        ctx + "." + dest
                    ]["pass"]
                    d[tag + ".base"] = ok and s.passes(tests, l, t, tag)
                    d[tag] = d[tag + ".base"] and s.passes(
                        tests, l, t, tag + ".specific"
                    )
                    if dest != "both":
                        d[tag + ".selective"] = (
                            d[tag]
                            and a[ctx + ".both"]["pass"]
                            and s.passes(tests, l, t, tag + ".drop")
                        )
                d["native." + dest] = d["loss." + dest] and d["switch." + dest]
                if dest != "both":
                    d["native." + dest + ".selective"] = (
                        d["loss." + dest + ".selective"]
                        and d["switch." + dest + ".selective"]
                    )
            d["predict.all"] = all(v for k, v in d.items() if k.startswith("predict."))
            out.update({f"{l}.{k}.{t}": b for k, b in d.items()})
    return out


def grade(x, checks):
    gates = {l: base.gate(d["clean"]) for l, d in x.items()}
    tests = trio_stats.evaluate(terms(x), family=p.FAMILY)
    return {
        "gate": gates,
        "audit": checks,
        "tests": tests,
        "verdict": verdict(gates, tests, checks),
        "scores": {l: base.rr.summarize(d) for l, d in x.items()},
    }


def main(root=p.p.p.ROOT):
    study = p.Study()
    return base.assemble(root, study, study.key, audit, grade)


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
