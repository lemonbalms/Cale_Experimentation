"""Evaluate the fixed ABCD prediction separately from the primary verdict."""

import hashlib
import json

import numpy as np

from experiments.cale import lab_plan, preflight, trio_stats
from experiments.cale import pivot_injection_boundary as plan
from experiments.cale import pivot_injection_report as main_report
from experiments.cale.causal_stats import check

p = plan.p
PREDICTION = "54367559bf6142a15aee0910cc72327a77b5c6df7a01ed42acaabbd20e26def3"


def terms(prefixes):
    out = {}
    for metric, values in prefixes.items():
        for name, key in (("amplification", "fixed"), ("shared_and_gain", "routed")):
            d = {}
            for who, cols in values.items():
                v = (np.array(cols["live"]) - np.array(cols[key])).reshape(4, 24)
                if metric == "wins":
                    check(
                        np.allclose(24 * v, np.rint(24 * v), atol=1e-9, rtol=0),
                        "integer wins",
                    )
                    v = np.rint(v * 24).astype(int)
                d[who] = v[:3] - v[3]
            for label, x in (
                ("raw", d["target"]),
                ("adjusted", d["target"] - d["control"]),
            ):
                last = x.sum(0) if metric == "wins" else x.mean(0)
                for group, z in zip(
                    ("WXYZ", "QRST", "JKLM", "mean"), [*x, last], strict=True
                ):
                    out[f"{name}.{group}.{label}.{metric}"] = (z, 0)
    check(len(out) == 32 and 2 * (main_report.COUNT + len(out)) <= p.FAMILY, "family")
    return out


def main(root=p.ROOT):
    path = root / "pivot-injection.json"
    primary = preflight.read(path)
    check(
        lab_plan.digest(plan.BOUNDARY) == PREDICTION
        and primary["plan"] == p.frozen()["plan"]
        and primary["repeated"]["valid"],
        "prediction or parent",
    )
    check(
        all(
            {w[-1] for w in four} == set(p.prev.ENDS[3 - k // 24])
            for panel in p.PLAN["panels"][1:]
            for k, four in enumerate(panel)
        ),
        "ending order",
    )
    results = {
        k: trio_stats.evaluate(terms(c["prefixes"]), family=p.FAMILY, strata=1)
        for k, c in primary["cohorts"].items()
    }
    check(set(results) == {"A", "B"}, "replicates")
    verdict = {}
    for name in ("amplification", "shared_and_gain"):
        for metric in ("margin", "wins"):
            verdict[name + "." + metric] = all(
                c[f"{name}.{s}.{who}.{metric}"]["pass"]
                for c in results.values()
                for s in ("WXYZ", "QRST", "JKLM", "mean")
                for who in ("raw", "adjusted")
            )
    return {
        "prediction": PREDICTION,
        "primary": hashlib.sha256(path.read_bytes()).hexdigest(),
        "win_divisor": {"each": 24, "mean": 72},
        "cohorts": results,
        "repeated": verdict,
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
