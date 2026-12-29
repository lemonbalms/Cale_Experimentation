"""Recompute the 208 interim check. There is no inference about replication here."""

import json

import numpy as np

from experiments.cale import lab_plan, preflight
from experiments.cale import recombine_data as data
from experiments.cale import recombine_joint as joint
from experiments.cale import recombine_order as order
from experiments.cale import recombine_plan as plan
from experiments.cale import recombine_report as report
from experiments.cale.causal_stats import check


def build():
    group = "208"
    native = preflight.read(plan.ROOT / "recombine-native.json")
    check(
        native == data.native() and all(x["pass"] for x in native.values()),
        "native checks",
    )
    check(
        joint.PROTOCOL == preflight.read(plan.ROOT / "recombine-joint-plan.json")
        and order.PLAN == preflight.read(plan.ROOT / "recombine-order-plan.json"),
        "secondary protocols",
    )
    primary = report.cohort(group, native[group])
    a, b = [order.half(s) for s in plan.COHORTS[group]]
    stats = order.summarize(
        {k: np.concatenate((v, b[0][k])) for k, v in a[0].items()}, False
    )
    pairs = [joint.half(s) for s in plan.COHORTS[group]]
    for x, y in zip(pairs, [a, b], strict=True):
        check(x["sources"] == y[1]["trials"], "changed score files")
    for layout in plan.LAYOUTS:
        cross = primary["layouts"][layout]["modes"]["queried.cross"]
        for answer, count in cross["arms"]["edit"]["choices"].items():
            check(
                count == sum(x["layouts"][layout]["choices"][answer] for x in pairs),
                "mismatched counts",
            )
    return {
        "group": group,
        "status": "interim_no_209_confirmation",
        "native": lab_plan.digest(native),
        "primary": primary,
        "same_receiver": pairs,
        "order_exploration": {"halves": [a[1], b[1]], "tests": stats},
    }


if __name__ == "__main__":
    print(json.dumps(build(), separators=(",", ":"), allow_nan=False))
