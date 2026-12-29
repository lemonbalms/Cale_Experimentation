"""Validate physical interventions and test the change in the pair-minus-first contrast."""

import json
import re
from functools import partial

import numpy as np

from experiments.cale import pivot_rank as p
from experiments.cale import pivot_value_report as v
from experiments.cale import preflight, trio_stats
from experiments.cale.causal_stats import check

base = v.base


def is_digest(value):
    return bool(re.fullmatch("[a-f0-9]{64}", value))


def matrices(metadata):
    out = {}
    for axis in p.AXES:
        ok = True
        for layer, z in metadata:
            a = z[axis]
            check(
                is_digest(z["base"])
                and is_digest(a["axis"])
                and a["restore"] == z["base"]
                and -1.000001 <= z["axis_cos"] <= 1.000001
                and np.isfinite(a["signal"])
                and a["signal"] > 0,
                "weight identity",
            )
            hashes = {a[e]["matrix"] for e in p.EDITS[:3]} | {z["base"]}
            check(len(hashes) == 4 and all(map(is_digest, hashes)), "matrix variants")
            for edit in p.EDITS[:3]:
                x = a[edit]
                check(
                    0 < x["size"] < float("inf")
                    and 0 <= x["relative_error"] < float("inf")
                    and abs(x["cos"]) <= 1.000001,
                    "invalid edit",
                )
                ok &= (
                    abs(x["size"] / a["remove"]["size"] - 1) <= 0.03
                    and (edit == "remove" or abs(x["cos"]) < 0.03)
                    and x["relative_error"] < 0.03
                )
        out[axis] = bool(ok)
    return out


def sources(root):
    files = [preflight.read(root / f"pivot-304/vrank-{j}.json") for j in range(3)]
    common = files[0]["audit"][0]
    weights = common["weights"]
    hashes = common["calibration"]
    check(
        len(hashes) == 3
        and all(map(is_digest, hashes))
        and [e[0] for e in weights] == list(p.ctl.LINEAR),
        "calibration identity",
    )
    for file in files:
        check(
            file["audit"][0]["weights"] == weights
            and file["audit"][0]["calibration"] == hashes
            and all(
                "weights" not in e and "calibration" not in e for e in file["audit"][1:]
            ),
            "different matrices",
        )
    return {"matrices": weights, "calibration": hashes, "pass": matrices(weights)}


def audit(rows, quality):
    check(
        len(rows) == 96
        and all([t[0] for t in r["reads"]] == list(p.ctl.LINEAR) for r in rows),
        "layer coverage",
    )
    damage = np.array([[t[1] for t in r["reads"]] for r in rows], float)
    check(
        damage.shape == (96, 6, 8, 3, 2)
        and np.isfinite(damage).all()
        and (damage >= 0).all()
        and not damage[:, :, [3, 7]].any(),
        "changed projection",
    )
    geo = np.array([r["geometry"] for r in rows], float)
    check(
        geo.shape == (96, 2, 4, 3)
        and np.isfinite(geo).all()
        and (geo[:, :, :2, :2] >= 0).all()
        and (geo[:, :, 2:, 2] == 0).all(),
        "source geometry",
    )
    out = []
    for t in range(2):
        norm, ratio, cos = np.moveaxis(geo[:, t], -1, 0)
        ok = (norm > 0) & (abs(ratio - 1) <= 0.03) & (abs(cos) < 0.03)
        a = {"source": bool(ok.all())}
        for i, axis in enumerate(p.AXES):
            d = damage[:, :, 4 * i : 4 * i + 3, :, t]
            n = (d > 0).any(1).sum(0)
            a[axis] = {
                "affected": n.tolist(),
                "mean_norm": d.mean((0, 1)).tolist(),
                "pass": quality[axis] and bool((n == 96).all()),
            }
        out.append(a)
    return out


def terms(data):
    tests = {}
    for l, x in data.items():
        for t in range(2):
            for m, k in v.METRICS.items():

                def add(name, z, threshold=0, l=l, t=t, m=m):
                    tests[f"{l}.{name}.{t}.{m}"] = (z, threshold)

                def metric(tag, prefix="", k=k, x=x, t=t, m=m):
                    name = ("native" if m == "wins" else "gap") if tag == "clean" else k
                    return x[prefix + tag][name][:, t]

                add("anchor", metric("post27"), 0.5 if m == "wins" else 0)
                add("second", metric("pair") - metric("first"))
                add(
                    "specific",
                    metric("pair")
                    - np.maximum.reduce([metric(tag) for tag in p.ctl.CONTROLS]),
                )
                for axis in p.AXES:
                    for tag in (*p.BACKGROUNDS, "difference"):

                        def calc(prefix, tag=tag, metric=metric):
                            if tag == "difference":
                                return metric("pair", prefix) - metric("first", prefix)
                            return metric(tag, prefix)

                        low = calc(axis + ".remove.")
                        add(axis + "." + tag, calc("") - low)
                        add(
                            axis + "." + tag + ".specific",
                            np.minimum(calc(axis + ".plus."), calc(axis + ".minus."))
                            - low,
                        )
    check(len(tests) == 152, "contrast count")
    return tests


def verdict(gates, tests, checks):
    out = {}
    for l in "AB":
        for t in range(2):

            def ok(*keys, l=l, t=t):
                return all(
                    tests[f"{l}.{name}.{t}.{m}"]["pass"]
                    for name in keys
                    for m in v.METRICS
                )

            native = gates[l]["pass"]
            a = checks[l][t]
            d = {
                "source": native and a["source"] and ok("anchor", "second", "specific")
            }
            for axis in p.AXES:
                for tag in (*p.BACKGROUNDS, "difference"):
                    key = axis + "." + tag
                    d[key] = (
                        (native if tag == "clean" else d["source"])
                        and a[axis]["pass"]
                        and ok(key, key + ".specific")
                    )
                d[axis + ".signal"] = d[axis + ".pair"] and d[axis + ".difference"]
            out.update({f"{l}.{k}.{t}": z for k, z in d.items()})
    return out


def grade(x, checks):
    gates = {l: base.gate(row["clean"]) for l, row in x.items()}
    tests = trio_stats.evaluate(terms(x), family=p.FAMILY)
    return {
        "gate": gates,
        "tests": tests,
        "audit": checks,
        "verdict": verdict(gates, tests, checks),
        "scores": {l: base.rr.summarize(row) for l, row in x.items()},
    }


def main(root=p.p.ROOT):
    study = p.Study()
    info = sources(root)
    result = base.assemble(
        root, study, study.key, partial(audit, quality=info["pass"]), grade
    )
    result["weights"] = info
    return result


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
