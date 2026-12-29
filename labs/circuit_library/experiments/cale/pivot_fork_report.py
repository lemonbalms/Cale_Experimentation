"""Rebuild both propagation settings from the same unmodified paired inputs."""

import json

import numpy as np

from experiments.cale import pivot_fork as p
from experiments.cale import pivot_splice_report as splice
from experiments.cale import trio_stats
from experiments.cale.causal_stats import check

s, base = splice.s, splice.base
OBJECTIVES = ("loss", "gain")


def audit(raw):
    check(
        len(raw) == 96
        and all(
            [z[0] for z in row["reads"]] == list(p.LINEAR)
            and all(len(z) == 3 for z in row["reads"])
            for row in raw
        ),
        "layer sequence",
    )
    damage, geom = [
        np.array([[z[j] for z in row["reads"]] for row in raw], float) for j in (1, 2)
    ]
    check(
        damage.shape == (96, 6, 6, 3, 2)
        and np.isfinite(damage).all()
        and (damage >= 0).all()
        and geom.shape == (96, 6, 8, 2, 2, 4),
        "fork dimensions",
    )
    check(
        np.array_equal(geom[:, :, :, 0, ..., 0], geom[:, :, :, 1, ..., 0]),
        "control reference",
    )
    out = []
    for t in (0, 1):
        group = {}
        j = b = 0
        for mode in p.MODE:
            for site, pos in p.SITES.items():
                g = np.swapaxes(geom[:, :, j : j + len(pos), :, t, :], 2, 3)
                counts = (damage[:, :, b, :, t] > 0).any(1).sum(0)
                group[f"{mode}.{site}"] = {
                    "pass": bool((counts == 96).all()),
                    "affected": counts.tolist(),
                    "controls": splice.controls(g),
                }
                b += 1
                j += len(pos)
        out.append(group)
    return out


def terms(x):
    tests = {}
    for l, row in x.items():
        for t in (0, 1):
            for m, other in s.value.METRICS.items():
                for label, field, sign in (
                    ("loss", "native" if m == "wins" else "gap", -1),
                    ("gain", other, 1),
                ):
                    unit = {}
                    baseline = row["clean"][field][:, t]
                    cells = {
                        name: (v[field][:, t] - baseline) * sign
                        for name, v in row.items()
                    }
                    for mode in p.MODE:
                        for site in p.SITES:
                            pref = f"{mode}.{site}."
                            for op in ("swap", "cut"):
                                unit[pref + op] = cells[pref + op]
                            unit[pref + "specific"] = cells[pref + "swap"] - np.maximum(
                                cells[pref + "move"], cells[pref + "rotate"]
                            )
                        for op in ("swap", "cut"):
                            a, b, c = [cells[f"{mode}.{k}.{op}"] for k in p.SITES]
                            values = {
                                "late": b - a,
                                "joint_over_three": c - a,
                                "joint_over_two": c - b,
                                "three_over_joint": a - c,
                                "two_over_joint": b - c,
                                "positive": c - a - b,
                                "negative": a + b - c,
                            }
                            unit.update(
                                {f"{mode}.{op}.{key}": v for key, v in values.items()}
                            )
                    for op in ("swap", "cut"):
                        for site in p.SITES:
                            d = cells[f"free.{site}.{op}"] - cells[f"last.{site}.{op}"]
                            unit[f"more.{site}.{op}"] = d
                            unit[f"less.{site}.{op}"] = -d
                    check(len(unit) == 58, "contrast coverage")
                    tests.update(
                        {f"{l}.{label}.{k}.{t}.{m}": (v, 0) for k, v in unit.items()}
                    )
    check(len(tests) == 928, "fork budget")
    return tests


def verdict(gates, tests, audits):
    out = {}
    for l in "AB":
        for t in range(2):
            a = audits[l][t]

            def ok(*names, labels=OBJECTIVES, l=l, t=t):
                return gates[l]["pass"] and s.passes(
                    tests, l, t, *(q + "." + n for q in labels for n in names)
                )

            d = {}
            for mode in p.MODE:
                for site in p.SITES:
                    k = f"{mode}.{site}"
                    measured = a[k]["pass"]
                    d[k + ".swap"] = measured and ok(k + ".swap")
                    d[k + ".transfer"] = (
                        d[k + ".swap"]
                        and a[k]["controls"]["pass"]
                        and ok(k + ".specific")
                    )
                    d[k + ".cut"] = measured and ok(k + ".cut", labels=("loss",))
                valid = all(a[f"{mode}.{site}"]["pass"] for site in p.SITES)
                d[mode + ".antagonism"] = (
                    valid
                    and d[mode + ".two.transfer"]
                    and ok(mode + ".swap.two_over_joint", mode + ".swap.negative")
                )
                d[mode + ".dominant"] = (
                    valid and d[mode + ".two.transfer"] and ok(mode + ".swap.late")
                )
                d[mode + ".joint_cut"] = (
                    valid
                    and d[mode + ".both.cut"]
                    and ok(
                        mode + ".cut.joint_over_three",
                        mode + ".cut.joint_over_two",
                        labels=("loss",),
                    )
                )
                d[mode + ".positive"] = valid and ok(mode + ".swap.positive")
                d[mode + ".negative"] = valid and ok(mode + ".swap.negative")
            for site in p.SITES:
                valid = all(a[f"{mode}.{site}"]["pass"] for mode in p.MODE)
                for way in ("more", "less"):
                    k = f"{way}.{site}."
                    d[k + "swap"] = valid and ok(k + "swap")
                    d[k + "cut"] = valid and ok(k + "cut", labels=("loss",))
                d[site + ".shared"] = all(
                    d[f"{mode}.{site}.transfer"] for mode in p.MODE
                )
            out.update({f"{l}.{k}.{t}": v for k, v in d.items()})
    return out


def paired(row, t):
    keep = row["clean"]["native"][:, t].astype(bool)
    trials = {}
    for mode in p.MODE:
        k = mode + ".two."
        active = keep & row[k + "swap"]["other"][:, t].astype(bool)
        for control in ("rotate", "move"):
            active &= row[k + control]["native"][:, t].astype(bool)
        trials[mode] = active
    trials["shared"] = trials["last"] & trials["free"]
    return {k: np.flatnonzero(v).tolist() for k, v in trials.items()}


def grade(x, checks):
    gates = {l: base.gate(row["clean"]) for l, row in x.items()}
    tests = trio_stats.evaluate(terms(x), family=p.FAMILY)
    return {
        "gate": gates,
        "tests": tests,
        "audit": checks,
        "verdict": verdict(gates, tests, checks),
        "scores": {l: base.rr.summarize(row) for l, row in x.items()},
        "paired": {l: [paired(row, t) for t in range(2)] for l, row in x.items()},
    }


def main(root=p.ROOT, key="fork"):
    study = p.Study(key)
    w = splice.weights(root, study)
    return base.assemble(root, study, study.key, audit, grade) | {"filters": w}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
