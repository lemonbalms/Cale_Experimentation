"""Recount paired read losses and native direction swaps with four matched controls."""

import json

import numpy as np

from experiments.cale import pivot_value_report as value
from experiments.cale import pivot_vcontrol as p
from experiments.cale import trio_stats
from experiments.cale.causal_stats import check

base = value.base


def audit(raw):
    check(
        len(raw) == 96
        and all(
            r["reads"] == list(range(25, 40))
            and [v[0] for v in r["targets"]] == list(p.LINEAR)
            for r in raw
        ),
        "hook coverage",
    )
    lengths = [
        n
        for n in (63, 64)
        if all(r.get("index") == [[35, n, 2], [39, n, 2]] for r in raw)
    ]
    check(len(lengths) == 1, "index coverage")
    geom = np.array([r["geometry"] for r in raw], float)
    moved = np.array([[v[2] for v in r["targets"]] for r in raw], float)
    loss = np.array([[v[1] for v in r["targets"]] for r in raw], float)
    check(
        geom.shape == (96, 2, 4, 3)
        and moved.shape == (96, 6, 3, 2, 4, 3)
        and loss.shape == (96, 6, 3, 2),
        "geometry dimensions",
    )
    check(
        all(np.isfinite(v).all() for v in (geom, moved, loss)) and (loss >= 0).all(),
        "damage",
    )
    check(
        (geom[:, :, 2:, 2] == 0).all() and (moved[:, :, :, :, :2, 2] == 0).all(),
        "geometry ordering",
    )
    result = []
    for t in range(2):

        def angles(a):
            norm, ratio, cos = np.moveaxis(a, -1, 0)
            # The two moves use torch.norm. Rotations use sqrt(sum(dx**2)).
            # Each kernel must repeat exactly, with at most one float32 ULP
            # between the two reductions. Test actual doses without rounding.
            check(
                (norm[..., 0] == norm[..., 1]).all()
                and (norm[..., 2] == norm[..., 3]).all()
                and (norm == norm.astype(np.float32)).all()
                and (
                    np.abs(norm[..., 0] - norm[..., 2])
                    <= np.spacing(
                        np.minimum(norm[..., 0], norm[..., 2]).astype(np.float32)
                    )
                ).all(),
                "unequal reference",
            )
            bad = (norm <= 0) | (abs(ratio - 1) > 0.03) | (abs(cos) >= 0.03)
            return {
                "min_norm": float(norm.min()),
                "range": [float(ratio.min()), float(ratio.max())],
                "max_cos": float(abs(cos).max()),
                "failed": np.flatnonzero(bad.reshape(96, -1).any(1)).tolist(),
            }

        summary = {"source": angles(geom[:, t]), "indexed_keys": lengths[0]}
        for j, label in enumerate(("open", "native", "solo")):
            d = loss[:, :, j, t]
            g = angles(moved[:, :, (0, 2, 1)[j], t])
            summary[label] = {
                "geometry": g,
                "affected": int((d > 0).any(1).sum()),
                "layers": {
                    str(k): int((d[:, idx] > 0).sum()) for idx, k in enumerate(p.LINEAR)
                },
                "pass": not g["failed"] and bool((d > 0).any(1).all()),
            }
        result.append(summary)
    return result


def terms(data):
    out = {}
    for l, x in data.items():
        for t in range(2):
            for m, k in value.METRICS.items():

                def add(name, d, threshold=0, l=l, t=t, m=m):
                    out[f"{l}.{name}.{t}.{m}"] = (d, threshold)

                def v(tag, x=x, k=k, t=t):
                    return x[tag][k][:, t]

                def best(tags, v=v):
                    return np.maximum.reduce([v(z) for z in tags])

                add("anchor", v("post27"), 0.5 if m == "wins" else 0)
                add("control", v("post27") - best(("clean", "post19", "rot+", "rot-")))
                add("second", v("pair") - v("first"))
                add("specific", v("pair") - best(p.CONTROLS))
                for label, top, low in (
                    ("open", "pair", "blocked"),
                    ("solo", "solo", "first"),
                ):
                    add(label, v(top) - v(low))
                    add(
                        label + ".specific",
                        v(top) - best([label + "." + s for s in p.CONTROLS]),
                    )
                nk = "native" if m == "wins" else "gap"

                def n(tag, x=x, nk=nk, t=t):
                    return x[tag][nk][:, t]

                ctr = ["native." + s for s in p.CONTROLS]
                add("native.loss", n("clean") - n("native.swap"))
                add(
                    "native.loss.specific",
                    np.minimum.reduce([n(s) for s in ctr]) - n("native.swap"),
                )
                add("native.gain", v("native.swap") - v("clean"))
                add("native.gain.specific", v("native.swap") - best(ctr))
                add("native.mean", n("clean") - n("native.mean"))
    check(len(out) == 104, "control comparison count")
    return out


def verdict(gates, tests, checks):
    out = {}
    for l in "AB":
        for t in range(2):

            def ok(*names, l=l, t=t):
                return all(
                    tests[f"{l}.{k}.{t}.{m}"]["pass"]
                    for k in names
                    for m in value.METRICS
                )

            g = gates[l]["pass"]
            a = checks[l][t]
            d = {"source": g and not a["source"]["failed"] and ok(*value.SOURCE)}
            for k in ("open", "solo"):
                d[k] = d["source"] and a[k]["pass"] and ok(k, k + ".specific")
            d["induced"] = d["open"] and d["solo"]
            for k in ("loss", "gain"):
                d[k] = (
                    g
                    and a["native"]["pass"]
                    and ok("native." + k, "native." + k + ".specific")
                )
            d["native"] = d["loss"] and d["gain"]
            d["midpoint"] = g and a["native"]["pass"] and ok("native.mean")
            out.update({f"{l}.{k}.{t}": v for k, v in d.items()})
    return out


def matching(x, t):
    w = {tag: r["other"][:, t].astype(bool) for tag, r in x.items()}
    clean = x["clean"]["native"][:, t].astype(bool)
    induced = clean & w["pair"] & ~w["blocked"] & ~w["first"] & w["solo"]
    natural = clean & w["native.swap"]
    for ctl in p.CONTROLS:
        induced &= ~(w[ctl] | w["solo." + ctl] | w["open." + ctl])
        natural &= x["native." + ctl]["native"][:, t].astype(bool)
    return {
        k: np.flatnonzero(a).tolist()
        for k, a in (
            ("induced", induced),
            ("native", natural),
            ("both", induced & natural),
        )
    }


def grade(x, checks):
    gates = {l: base.gate(d["clean"]) for l, d in x.items()}
    tests = trio_stats.evaluate(terms(x), family=p.FAMILY)
    return {
        "gate": gates,
        "audit": checks,
        "tests": tests,
        "verdict": verdict(gates, tests, checks),
        "scores": {l: base.rr.summarize(d) for l, d in x.items()},
        "joint": {l: [matching(d, t) for t in range(2)] for l, d in x.items()},
    }


def main(root=p.p.ROOT):
    study = p.Study()
    result = base.assemble(root, study, study.key, audit, grade)
    for i, group in enumerate(p.GROUPS):
        for j, l in enumerate(study.timing.PROMPTS):
            actual = [r["indexed_keys"] for r in result["cohorts"][group]["audit"][l]]
            check(
                actual == study.inputs()["meta"][2 * i + j]["length"], "prompt length"
            )
    return result


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
