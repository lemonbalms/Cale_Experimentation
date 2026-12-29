"""Reassemble all fixed cases, audit geometry and test both origins separately."""

import json

import numpy as np

from experiments.cale import pivot_state as p
from experiments.cale import pivot_value_report as value
from experiments.cale import trio_stats
from experiments.cale.causal_stats import check

base = value.base


def span(x):
    return [float(x.min()), float(x.max())]


def extract(raw, width):
    check(
        len(raw) == 96
        and all(
            [a[0] for a in row["reads"]] == list(p.LINEAR)
            and all(len(a) == width + 1 for a in row["reads"])
            for row in raw
        ),
        "layer coverage",
    )
    data = [
        np.array([[r[j] for r in row["reads"]] for row in raw], float)
        for j in range(1, width + 1)
    ]
    geo = np.array([row["geometry"] for row in raw], float)
    check(
        geo.shape == (96, 2, 4, 3) and all(np.isfinite(x).all() for x in [*data, geo]),
        "nonfinite or layout",
    )
    check((geo[:, :, 2:, 2] == 0).all() and (data[0] >= 0).all(), "angles or damage")
    return geo, *data


def source_ok(g):
    return bool(
        (g[..., 0] > 0).all()
        and (abs(g[..., 1] - 1) <= 0.03).all()
        and (abs(g[..., 2]) < 0.03).all()
    )


def audit(raw):
    geo, damage, dose, post = extract(raw, 3)
    check(
        damage.shape == (96, 6, 4, 2)
        and dose.shape == (96, 6, 2, 2)
        and post.shape == (96, 6, 2, 2, 3),
        "write dimensions",
    )
    check(
        (post[..., :2] >= 0).all() and (abs(post[..., 2]) <= 1.000001).all(),
        "write metrics",
    )
    out = []
    for t in (0, 1):
        move = dose[:, :, t]
        changes = post[:, :, t]
        n = (damage[:, :, :, t] > 0).any(1).sum(0)
        ok = source_ok(geo[:, t]) and bool(
            (move[..., 0] > 0).all() and (abs(move[..., 1] - 1) <= 0.03).all()
        )
        out.append(
            {
                "pass": ok and bool((n == 96).all()),
                "affected": n.tolist(),
                "layers": (damage[:, :, :, t] > 0).sum(0).tolist(),
                "dose": span(move[..., 1]),
                "post_mean": changes.mean((0, 1)).tolist(),
                "layer_means": changes.mean(0).tolist(),
            }
        )
    return out


def source(x, t, metric):
    def v(key):
        return x[key][value.METRICS[metric]][:, t]

    return {
        "anchor": (v("post27"), 0.5 if metric == "wins" else 0),
        "control": (
            v("post27")
            - np.maximum.reduce([v(s) for s in ("clean", "rot+", "rot-", "post19")]),
            0,
        ),
        "second": (v("pair") - v("first"), 0),
        "specific": (
            v("pair")
            - np.maximum.reduce([v(s) for s in ("prev", "next", "plus", "minus")]),
            0,
        ),
    }


def contrasts():
    yield "full", 7, 0
    yield "inner.add", 6, 0
    yield "inner.drop", 7, 1
    for bit, mask in (("three", 4), ("two", 2), ("rest", 1)):
        yield bit + ".add", mask, 0
        yield bit + ".drop", 7, 7 - mask
        if mask != 1:
            yield bit + ".pair", 6, 6 - mask
            yield bit + ".residual", mask + 1, 1
            yield bit + ".rival", mask, 6 - mask
            yield bit + ".end", mask, 1


def terms(x):
    tests = {}
    for l, row in x.items():
        for t in (0, 1):
            for m, key in value.METRICS.items():
                unit = source(row, t, m)
                for origin in p.ORIGINS:
                    values = [row["first"][key][:, t]] + [
                        row[origin + "." + mask][key][:, t] for mask in p.MASKS
                    ]
                    for name, a, b in contrasts():
                        unit[origin + "." + name] = (values[a] - values[b], 0)
                tests.update({f"{l}.{k}.{t}.{m}": v for k, v in unit.items()})
    check(len(tests) == 304, "write contrasts")
    return tests


def passes(tests, l, t, *names):
    return all(tests[f"{l}.{k}.{t}.{m}"]["pass"] for k in names for m in value.METRICS)


def verdict(gates, tests, audits):
    out = {}
    for l in "AB":
        for t in (0, 1):
            ok = (
                gates[l]["pass"]
                and audits[l][t]["pass"]
                and passes(tests, l, t, *value.SOURCE)
            )
            d = {"source": ok}
            for o in p.ORIGINS:

                def passed(*labels, o=o, l=l, t=t):
                    return passes(tests, l, t, *(o + "." + v for v in labels))

                full = d[o + ".full"] = ok and passed("full")
                inner = d[o + ".inner"] = full and passed("inner.add", "inner.drop")
                d[o + ".rest"] = full and passed("rest.add", "rest.drop")
                for label in ("three", "two"):
                    name = o + "." + label
                    for k in ("add", "drop", "pair", "residual"):
                        d[name + "." + k] = full and passed(label + "." + k)
                    d[name] = inner and all(
                        d[name + "." + k] for k in ("add", "drop", "pair", "residual")
                    )
                    d[name + ".dominant"] = d[name] and passed(
                        label + ".rival", label + ".end"
                    )
            for label in (
                "full",
                "inner",
                "three",
                "two",
                "rest",
                "three.dominant",
                "two.dominant",
            ):
                d["both." + label] = all(d[o + "." + label] for o in p.ORIGINS)
            out.update({f"{l}.{k}.{t}": b for k, b in d.items()})
    return out


def joint(x, t):
    w = {k: a["other"][:, t].astype(bool) for k, a in x.items()}
    keep = x["clean"]["native"][:, t].astype(bool) & w["pair"]
    for k in ("first", "prev", "next", "plus", "minus"):
        keep &= ~w[k]
    out = {"source": np.flatnonzero(keep).tolist()}
    for bit, role in enumerate(("three", "two", "rest")):
        common = keep.copy()
        for origin in p.ORIGINS:
            valid = keep.copy()
            for mask in p.MASKS:
                valid &= w[origin + "." + mask] == int(mask[bit])
            out[origin + "." + role] = np.flatnonzero(valid).tolist()
            common &= valid
        out["both." + role] = np.flatnonzero(common).tolist()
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
        "joint": {l: [joint(d, t) for t in (0, 1)] for l, d in x.items()},
    }


def main(root=p.p.ROOT):
    study = p.Study()
    return base.assemble(root, study, study.key, audit, grade)


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
