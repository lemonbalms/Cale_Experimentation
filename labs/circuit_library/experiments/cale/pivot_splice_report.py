"""Recount a single causal filter use on two complementary backgrounds."""

import json

import numpy as np

from experiments.cale import pivot_splice as p
from experiments.cale import pivot_tap_report as tap
from experiments.cale import preflight, trio_stats
from experiments.cale.causal_stats import check

s = tap.s
base = s.base


def controls(g):
    check(
        np.isfinite(g).all()
        and g.shape[-1] == 4
        and (g[..., :3] >= 0).all()
        and (abs(g[..., 3]) <= 1.000001).all(),
        "control geometry",
    )
    # Input is (list, layer, move/rotation, [optional sites], four statistics).
    bad = (g[..., 0] <= 0) | (g[..., 1] <= 0) | (abs(g[..., 2] - 1) > 0.03)
    bad[:, :, 1] |= abs(g[:, :, 1, ..., 3]) >= 0.03
    return {
        "pass": not bad.any(),
        "failed": np.flatnonzero(bad.reshape(len(bad), -1).any(1)).tolist(),
        "size": s.span(g[:, :, 0, ..., 0]),
        "move": s.span(g[:, :, 0, ..., 2]),
        "rotate": s.span(g[:, :, 1, ..., 2]),
        "cos": float(abs(g[:, :, 1, ..., 3]).max()),
    }


def audit(raw):
    geo, damage, dose = s.extract(raw, 2)
    check(
        damage.shape == (96, 6, 2, 3, 2) and dose.shape == (96, 6, 2, 2, 3, 2, 4),
        "splice dimensions",
    )
    check(
        np.array_equal(dose[:, :, :, 0, :, :, 0], dose[:, :, :, 1, :, :, 0]),
        "unpaired controls",
    )
    out = []
    for t in (0, 1):
        d = damage[..., t]
        a = {
            "pass": bool((d > 0).all()),
            "source": s.source_ok(geo[:, t]),
            "damage": s.span(d),
        }
        for z, name in enumerate(("cut", "rescue")):
            a[name] = {
                tag: controls(dose[:, :, z, :, :, t, :][:, :, :, b])
                for b, tag in enumerate(p.BACKGROUNDS)
            }
        out.append(a)
    return out


def weights(root, study):
    ref = preflight.read(root / "pivot-tap.json")["weights"]["layers"]
    check(tap.filters(ref), "prior weights")
    wanted = [
        [l, {k: x[k] for k in ("base", "lag0", "lag1", "restore")}] for l, x in ref
    ]
    for j in range(3):
        raw = preflight.read(root / f"pivot-{study.GROUPS[0]}/{study.key}-{j}.json")[
            "audit"
        ]
        check(
            raw[0].get("weights") == wanted
            and all("weights" not in a for a in raw[1:]),
            "filter drift",
        )
    return wanted


def terms(data):
    tests = {}
    for l, x in data.items():
        for t in (0, 1):
            for m, key in s.value.METRICS.items():

                def metric(tag, pre="", m=m, t=t, x=x, key=key):
                    if tag == "difference":
                        return x[pre + "pair"][key][:, t] - x[pre + "first"][key][:, t]
                    k = ("native" if m == "wins" else "gap") if tag == "clean" else key
                    return x[pre + tag][k][:, t]

                unit = {
                    "anchor": (metric("post27"), 0.5 if m == "wins" else 0),
                    "second": (metric("difference"), 0),
                    "specific": (
                        metric("pair")
                        - np.maximum.reduce([metric(a) for a in p.rank.ctl.CONTROLS]),
                        0,
                    ),
                }
                for tag in tap.CHANNELS:
                    a = metric(tag)
                    g, c, r, cm, cr, rm, rr, _ = [metric(tag, e + ".") for e in p.EDITS]
                    for k, v in [
                        ("global", a - g),
                        ("cut", a - c),
                        ("cut.specific", np.minimum(cm, cr) - c),
                        ("rescue", r - g),
                        ("rescue.specific", r - np.maximum(rm, rr)),
                    ]:
                        unit[tag + "." + k] = (v, 0)
                tests.update({f"{l}.{k}.{t}.{m}": v for k, v in unit.items()})
    check(len(tests) == 184, "splice tests")
    return tests


def verdict(gates, tests, audits):
    out = {}
    for l in "AB":
        for t in (0, 1):
            a = audits[l][t]
            native = gates[l]["pass"]
            d = {
                "source": native
                and a["source"]
                and s.passes(tests, l, t, "anchor", "second", "specific")
            }
            for tag in tap.CHANNELS:
                ok = a["pass"] and (native if tag == "clean" else d["source"])
                d[tag + ".global"] = ok and s.passes(tests, l, t, tag + ".global")
                for k in ("cut", "rescue"):
                    names = ("first", "pair") if tag == "difference" else [tag]
                    key = tag + "." + k
                    d[key + ".raw"] = ok and s.passes(tests, l, t, key)
                    d[key] = (
                        d[key + ".raw"]
                        and all(a[k][name]["pass"] for name in names)
                        and s.passes(tests, l, t, key + ".specific")
                    )
                d[tag] = all(d[tag + "." + key] for key in ("global", "cut", "rescue"))
            for k in ("", ".cut", ".rescue"):
                d["signal" + k] = d["pair" + k] and d["difference" + k]
            out.update({f"{l}.{k}.{t}": v for k, v in d.items()})
    return out


def grade(x, checks):
    gates = {l: base.gate(d["clean"]) for l, d in x.items()}
    tests = trio_stats.evaluate(terms(x), family=p.FAMILY)
    return {
        "gate": gates,
        "tests": tests,
        "audit": checks,
        "verdict": verdict(gates, tests, checks),
        "scores": {l: base.rr.summarize(d) for l, d in x.items()},
    }


def main(root=p.rank.p.ROOT):
    study = p.Study()
    w = weights(root, study)
    return base.assemble(root, study, study.key, audit, grade) | {"filters": w}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
