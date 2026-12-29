"""Rebuild the native gate, side contrasts and intervention checks."""

import json
import sys

from experiments.cale import flank_baseline as b
from experiments.cale import flank_data as data
from experiments.cale import flank_plan as p
from experiments.cale import flank_stats as stats
from experiments.cale import lab_plan, preflight
from experiments.cale import tandem_report as t
from experiments.cale.causal_stats import check


def verified():
    check(p.check_selection() == 8208, "overlap")
    baseline = preflight.read(p.ROOT / "flank-native.json")
    for group in p.COHORTS:
        check(
            baseline[group]["pass"] and b.confirm(group, p) == baseline[group],
            "failed native gate",
        )
    return baseline


def one(group, baseline):
    cuts = {}
    metrics = {k: [] for k in t.METRICS}
    for cut in p.LAYERS:
        x, y, gaps, meta = data.gather(group, cut)
        check(
            [s["reference"] for s in meta] == baseline["references"], "changed scores"
        )
        check((y[0] == y[2]).all(), "wrong task")
        diag = data.diagnostics(x, y, gaps)
        counts = {
            l: {d: data.wins(x, y, d, l, cut) for d in p.MASKS} for l in t.LAYOUTS
        }
        cuts[str(cut)] = {"refs": meta, "gap": diag, "events": counts}
        measured = {k: t.r.b.features(v, y) for k, v in x.items()}
        for metric in t.METRICS:
            metrics[metric].append({k: v[metric] for k, v in measured.items()})
    results = {}
    for layout in t.LAYOUTS:
        print(group, layout, file=sys.stderr, flush=True)
        results[layout] = {
            k: stats.evaluate(pair, layout, k) for k, pair in metrics.items()
        }
    return {"cuts": cuts, "tests": results}


def consensus(groups, layouts):
    tests = [
        g["tests"][layout][m]
        for g in groups.values()
        for layout in layouts
        for m in t.METRICS
    ]
    sides = {}
    for k in stats.SIDES:
        measures = {}
        for cut in ("19", "23", "decrease"):
            values = [r["sides"][k][cut] for r in tests]
            checks = {"pass": all(q["pass"] for q in values)}
            for mode in ("raw", "adjusted"):
                checks[mode] = {
                    h: all(q[mode]["tests"][h]["pass"] for q in values)
                    for h in ("raw", "n0", "n1", "other")
                }
            if "equivalence" in values[0]:
                checks["equivalence"] = all(q["equivalence"]["pass"] for q in values)
            measures[cut] = checks
        sides[k] = measures
    joint = {}
    for cut in ("19", "23"):
        records = [r["joint"][d][cut] for r in tests for d in p.MASKS]
        checks = {
            k: all(a["tests"][k]["pass"] for a in records) for k in records[0]["tests"]
        }
        checks["recovery"] = all(checks.values())
        checks["strong"] = checks["recovery"] and all(
            g["cuts"][cut]["events"][layout][d]["strong_retention"]
            for g in groups.values()
            for layout in layouts
            for d in p.MASKS
        )
        joint[cut] = checks
    joint["decrease"] = all(
        r["joint"][d]["decrease"]["pass"] for r in tests for d in p.MASKS
    )
    return {"sides": sides, "joint": joint}


def build():
    base = verified()
    groups = {g: one(g, base[g]) for g in p.COHORTS}
    return {
        "native": lab_plan.digest(base),
        "pilot": p.SELECTION,
        "criteria": lab_plan.digest(p.RULES),
        "primary": consensus(groups, ("live", "fixed")),
        "locked": consensus(groups, ("lock", "lock_fixed")),
        "groups": groups,
    }


if __name__ == "__main__":
    print(json.dumps(build(), allow_nan=False, indent=2))
