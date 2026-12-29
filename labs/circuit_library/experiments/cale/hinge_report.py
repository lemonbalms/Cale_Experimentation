"""Replay 219/220 without weights. Do not select lists by their outcomes."""

import json
from itertools import combinations

import numpy as np

from experiments.cale import hinge_data as data
from experiments.cale import hinge_plan as p
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check
from experiments.cale.recombine_data import strength
from experiments.cale.spacing_data import tests


def diagnostics(records, batch, *, n=96):
    check(len(records) == n and n in (48, 96), "sample")
    size = {"outside24": (55, 38), "prefix23": (54, 68)}
    signals = ("edit", "block", "keep")
    for record in records:
        check(
            set(record) == {*size, "only_u"} | (set() if batch else set(signals)),
            "diagnostics",
        )
        for key, limits in size.items():
            check(
                all(
                    type(x) is int and 0 <= x <= cap
                    for x, cap in zip(record[key], limits, strict=True)
                ),
                "position count",
            )
        check(record["only_u"] is (not any(record["outside24"])), "location check")
    out = {}
    for key in size:
        a = np.array([v[key] for v in records])
        out[key] = {
            "changed_lists": (a > 0).sum(0).tolist(),
            "max_positions": a.max(0).tolist(),
        }
    out["only_u"] = sum(not any(v["outside24"]) for v in records)
    if batch:
        return out
    for name in signals:
        measurements = []
        for r in records:
            v = r[name]
            check(
                set(v) == {"length", "error", "cos"}
                and np.shape(v["length"]) == (1, 1)
                and np.shape(v["cos"]) == (2, 1, 1),
                "direction metadata",
            )
            measurements.append(
                [v["length"][0][0], v["error"], *(abs(t[0][0]) for t in v["cos"])]
            )
        a = np.array(measurements)
        check(np.isfinite(a).all() and a.min() >= 0, "direction range")
        out[name] = {
            "min_length": float(a[:, 0].min()),
            "max_error": float(a[:, 1].max()),
            "max_abs_cos": float(a[:, 2:].max()),
            "passed": bool(
                a[:, 0].min() > 0 and a[:, 1].max() <= 1e-9 and a[:, 2:].max() < 0.95
            ),
        }
    return out


def endpoints(k, y):
    if k.startswith("reverse.") or k == "1":
        return y[:, 1], y[:, 0]
    if k.startswith("second.") or k == "4":
        return y[:, 4], y[:, 5]
    if k == "5":
        return y[:, 5], y[:, 4]
    return y[:, 0], y[:, 1]


def summary(z, y):
    info = {}
    for k, s in z.items():
        a, b = endpoints(k, y)
        old, new = strength(s, a), strength(s, b)
        info[k] = {
            "old": int((old["choice"] > 0).sum()),
            "new": int((new["choice"] > 0).sum()),
            "ties": int((old["win"] == 4).sum()),
            "new_margin": round(float(new["margin"].mean()), 7),
            "old_margin": round(float(old["margin"].mean()), 7),
        }
    return info


def paired(z, y):
    old = {k: strength(s, y[:, 0]) for k, s in z.items()}
    new = {k: strength(s, y[:, 1]) for k, s in z.items()}
    terms = {}

    def gap(k):
        rows = np.arange(len(y))
        return z[k][rows, y[:, 1]] - z[k][rows, y[:, 0]]

    terms["site.interaction"] = gap("lu") - gap("l") - gap("u") + gap("0")
    for metric in ("choice", "margin"):
        for k, target in (("l", old), ("neutral", old), ("suffix", new)):
            terms[f"checks.{metric}.{k}"] = target[k][metric]
        for name, target, arm, refs in (
            ("site", new, "lu", ("l", "u", "lv", "lw", "rot0", "rot1")),
            ("keep", new, "u.keep", ("l", "v.keep", "w.keep", "u.keep0", "u.keep1")),
            (
                "block",
                old,
                "u.block",
                ("lu", "v.block", "w.block", "u.block0", "u.block1"),
            ),
        ):
            v = target[arm][metric]
            terms[f"{name}.{metric}.direct"] = v
            for ref in refs:
                terms[f"{name}.{metric}.vs_{ref}"] = v - target[ref][metric]
    return terms


def joint(z, y):
    def matches(k, i):
        return strength(z[k], y[:, i])["choice"] > 0

    switch = matches("l", 0) & matches("lu", 1)
    block = matches("u.block", 0)
    keep = matches("u.keep", 1)
    # Give the unconditional denominator and counts on the L-old, LU-new subset.
    return {
        "lists": len(y),
        "switched": int(switch.sum()),
        "both": int((block & keep).sum()),
        "block_on_switch": int((switch & block).sum()),
        "keep_on_switch": int((switch & keep).sum()),
        "all_four": int((switch & block & keep).sum()),
    }


def assess(z, y, logs, reference, mode):
    check(
        all(np.array_equal(z[str(k)], reference[str(k)]) for k in p.ROWS),
        "baseline replay",
    )
    check(np.array_equal(y[:, 0], y[:, 2]) and np.all(y[:, 0] != y[:, 1]), "labels")
    diag = diagnostics(logs, mode == "batch")
    report = {"counts": summary(z, y), "joint": joint(z, y), "diagnostics": diag}
    if mode == "batch":
        return report
    check(
        np.array_equal(z["u.rescue"], z["lu"])
        and np.array_equal(z["u.revert"], z["l"]),
        "restoration",
    )
    stats = tests(paired(z, y))
    passed = {
        k: all(v["pass"] for name, v in stats.items() if name.startswith(k + "."))
        for k in ("checks", "site", "block", "keep")
    }
    site = passed["site"] and passed["checks"] and diag["edit"]["passed"]
    path = site and all(passed[k] and diag[k]["passed"] for k in ("block", "keep"))
    report.update(tests=stats, components=passed, site=site, path=path)
    return report


def sensitivity(z):
    result = {}
    for a, b in combinations(p.MODES, 2):
        comparison = {}
        for key in ("0", *p.CORE):
            x, y = z[a][key], z[b][key]
            comparison[key] = {
                "logits_changed": int(np.any(x != y, axis=1).sum()),
                "top_set_changed": int(
                    np.any(
                        (x == x.max(1, keepdims=True))
                        != (y == y.max(1, keepdims=True)),
                        axis=1,
                    ).sum()
                ),
            }
        result[a + "-" + b] = comparison
    return result


def prefix_breakdown(z, y, logs):
    """Descriptive only, added after inspecting the first 48 lists of 219."""
    a = np.array([row["prefix23"] + row["outside24"] for row in logs])
    groups = {}
    for label, mask in (("equal", a[:, 2] == 0), ("changed", a[:, 2] > 0)):
        groups[label] = joint({k: v[mask] for k, v in z.items()}, y[mask])
    return {
        "min_positions": a.min(0).tolist(),
        "max_positions": a.max(0).tolist(),
        "by_before_u_at_24": groups,
    }


def main(root):
    native = data.native(root)
    check(
        native["passed"] and native == preflight.read(p.ROOT / "hinge-native.json"),
        "native gate",
    )
    base, _ = data.collect(root, "base")
    rows, hashes = data.collect(root, "edit")
    reports, variation, exploratory = {}, {}, {}
    for g in p.COHORTS:
        reports[g] = {}
        exploratory[g] = {}
        scores = {}
        for m in p.MODES:
            y, z, logs = data.cohort(rows, g, m)
            ref = data.cohort(base, g, m)[1]
            reports[g][m] = assess(z, y, logs, ref, m)
            exploratory[g][m] = prefix_breakdown(z, y, logs)
            scores[m] = z
        variation[g] = sensitivity(scores)
    decision = {
        k: all(group[m][k] for group in reports.values() for m in p.MODES[:2])
        for k in ("site", "path")
    }
    return {
        "native": lab_plan.digest(native),
        "hashes": hashes,
        "groups": reports,
        "variation": variation,
        "exploratory": exploratory,
        "decision": decision,
    }


if __name__ == "__main__":
    print(json.dumps(main(p.ROOT), indent=2, allow_nan=False))
