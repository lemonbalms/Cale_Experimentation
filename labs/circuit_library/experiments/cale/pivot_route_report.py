"""Audit the exact row transfers, background controls and matched read repairs."""

import json
import sys
from functools import partial

import numpy as np

from experiments.cale import pivot_pair_report as base
from experiments.cale import pivot_route as p
from experiments.cale import trio_stats
from experiments.cale.causal_stats import check


def audit(raw, spec):
    # Keep chronological order even when the reader type alternates.
    layers = list(range(32, 40))
    check(
        len(raw) == 96
        and all(
            r["early"] == list(range(25, 32)) and [x[0] for x in r["reads"]] == layers
            for r in raw
        ),
        "hook coverage",
    )
    a = np.asarray([r["geometry"] for r in raw], float)
    check(
        a.shape == (96, 2, 4, 3) and np.isfinite(a).all() and (a[..., :2] >= 0).all(),
        "geometry",
    )
    check(
        (a[..., 0] == a[..., :1, 0]).all() and (a[:, :, 2:, 2] == 0).all(),
        "geometry identity",
    )
    damage = np.asarray([[x[1:] for x in r["reads"]] for r in raw], float)
    check(
        damage.shape == (96, 8, 4, 2)
        and np.isfinite(damage).all()
        and (damage >= 0).all(),
        "cut norms",
    )
    out = []
    for t in range(2):
        norm, ratio, cos = np.moveaxis(a[:, t], -1, 0)
        fail = (norm <= 0) | (np.abs(ratio - 1) > 0.03) | (np.abs(cos) >= 0.03)
        by_site = {}
        for j, tag in enumerate(p.REPAIRS):
            d = damage[:, :, j, t]
            affected = [
                int((d[:, [spec.steps[i] == n for i in layers]] > 0).any(1).sum())
                for n in (1, 2)
            ]
            by_site[tag] = {
                "affected": affected,
                "layers": {
                    str(i): {
                        "changed": int((d[:, k] > 0).sum()),
                        "mean_norm": float(d[:, k].mean()),
                    }
                    for k, i in enumerate(layers)
                },
            }
        out.append(
            {
                "geometry": {
                    "min_norm": float(norm.min()),
                    "range": [float(ratio.min()), float(ratio.max())],
                    "max_cos": float(np.abs(cos).max()),
                    "failures": np.flatnonzero(fail.any(1)).tolist(),
                },
                "cuts": by_site,
                "pass": not fail.any()
                and all(min(r["affected"]) == 96 for r in by_site.values()),
            }
        )
    return out


def verdict(gates, tests, checks):
    check(len(tests) == p.FAMILY // 2, "test count")
    out = {}
    for l in "AB":
        for t in range(2):

            def ok(*tags, l=l, t=t):
                return all(
                    tests[f"{l}.{name}.{t}.{metric}"]["pass"]
                    for name in tags
                    for metric in p.timing.METRICS
                )

            passed = (
                gates[l]["pass"]
                and checks[l][t]["pass"]
                and ok("anchor", "control", "second", "specific")
            )
            d = {"source": passed}
            for e in "01":
                both = passed and ok("joint." + e)
                d["joint." + e] = both
                for role in ("sender", "middle"):
                    d[role + "." + e] = both and ok(
                        f"{role}.add.{e}", f"{role}.drop.{e}"
                    )
                d["selective." + e] = d["sender." + e] and ok("prefer." + e)
            d["selective"] = d["selective.0"] and d["selective.1"]
            for branch in "ab":
                for context in ("00", "01", "10", "11"):
                    d[f"{branch}.{context}"] = d["selective." + context[0]] and ok(
                        f"{branch}.add.{context}", f"{branch}.drop.{context}"
                    )
                d[branch] = d["selective"] and all(
                    d[f"{branch}.{c}"] for c in ("00", "01", "10", "11")
                )
            out.update({f"{l}.{k}.{t}": v for k, v in d.items()})
    return out


def joint(x, t):
    """Counts only. Never select the sample for the formal tests here."""
    y = {k: v["other"][:, t].astype(bool) for k, v in x.items()}
    correct = x["clean"]["native"][:, t].astype(bool)
    correct_both = x["clean"]["native"].all(1)
    control = correct & y["1111"] & ~y["first"]
    for arm in ("prev", "next", "plus", "minus"):
        control &= ~y[arm]
    # Per-list necessity, solo sufficiency and rescue on both backgrounds.
    complete = control.copy()
    each = {}
    for e in "01":
        r = (
            control
            & ~y[e + "000"]
            & y[e + "110"]
            & ~y[e + "001"]
            & y[e + "111"]
            & y["repair." + e + ".-3"]
        )
        each[e] = int(r.sum())
        complete &= r
    patterns = {}
    for branch, solo, other in (("a", "10", "01"), ("b", "01", "10")):
        found = complete.copy()
        by_context = {}
        for e in "01":
            for m in "01":
                r = (
                    complete
                    & ~y[e + "00" + m]
                    & y[e + solo + m]
                    & ~y[e + other + m]
                    & y[e + "11" + m]
                )
                by_context[e + m] = int(r.sum())
                found &= r
        patterns[branch] = {
            "per_context": by_context,
            "all": int(found.sum()),
            "indices": np.flatnonzero(found).tolist(),
        }
    return {
        "original_both": int(correct_both.sum()),
        "controlled": int(control.sum()),
        "by_background": each,
        "sender_both": int(complete.sum()),
        "also_native_both": int((complete & correct_both).sum()),
        "indices": np.flatnonzero(complete).tolist(),
        "subsets": patterns,
    }


def grade(x, checks):
    gates = {l: base.gate(d["clean"]) for l, d in x.items()}
    tests = trio_stats.evaluate(p.terms(x), family=p.FAMILY)
    return {
        "gate": gates,
        "audit": checks,
        "tests": tests,
        "verdict": verdict(gates, tests, checks),
        "scores": {l: base.rr.summarize(d) for l, d in x.items()},
        "joint": {l: [joint(d, t) for t in range(2)] for l, d in x.items()},
    }


def components(raw, spec):
    """Require a nonzero local cut before direct restoration for every probe."""
    original = audit(raw, spec)
    sizes = [
        n
        for n in (63, 64)
        if all(r.get("index") == [[35, n, 4], [39, n, 4]] for r in raw)
    ]
    check(len(sizes) == 1, "final attention coverage")
    for d in original:
        d["indexed_keys"] = sizes[0]
    layers = list(range(32, 40))
    check(
        all([x[0] for x in r["projections"]] == layers for r in raw),
        "projection coverage",
    )
    v = np.asarray([[x[1:] for x in r["projections"]] for r in raw], float)
    check(
        v.shape == (96, 8, 4, 2) and np.isfinite(v).all() and (v >= 0).all(),
        "projected norms",
    )
    for t, d in enumerate(original):
        stats = {}
        for j, name in enumerate(("value.0", "rest.0", "value.1", "rest.1")):
            x = v[:, :, j, t]
            stats[name] = {
                "affected": [
                    int((x[:, [spec.steps[i] == k for i in layers]] > 0).any(1).sum())
                    for k in (1, 2)
                ],
                "layers": {
                    str(i): {
                        "mean_norm": float(x[:, m].mean()),
                        "changed": int((x[:, m] > 0).sum()),
                    }
                    for m, i in enumerate(layers)
                },
            }
        d["projections"] = stats
        d["pass"] = d["pass"] and all(min(r["affected"]) == 96 for r in stats.values())
    return original


def main(key, root=p.ROOT):
    if key == "parts":
        from experiments.cale import pivot_content

        study = pivot_content.Study()
        verify = components
    else:
        study = p.Study(key)
        verify = audit
    result = base.assemble(root, study, key, partial(verify, spec=study), grade)
    if key == "parts":
        meta = study.inputs()["meta"]
        for i, tag in enumerate(study.GROUPS):
            for j, label in enumerate(study.timing.PROMPTS):
                rows = result["cohorts"][tag]["audit"][label]
                check(
                    [r["indexed_keys"] for r in rows] == meta[2 * i + j]["length"],
                    "indexed sequence length",
                )
    return result


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1]), indent=2, allow_nan=False))
