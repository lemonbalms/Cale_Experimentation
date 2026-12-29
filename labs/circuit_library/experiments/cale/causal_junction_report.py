"""Determine whether isolated and joint clamps alter the display-only relay."""

import numpy as np

from experiments.cale import causal_conduit_report as common
from experiments.cale import causal_junction as p
from experiments.cale import causal_recenter_report as rc

FROZEN = "ec03423307dc1683b640dab7ce49809a4af2f9dff58a4170b76288c207393ab2"


def interval(x, n):
    tail = 0.025 / n
    lo, hi = np.quantile(x[rc.resample()].mean(1), [tail, 1 - tail])
    panels = x.reshape(2, 24).mean(1).tolist()
    return {
        "ci": [float(lo), float(x.mean()), float(hi)],
        "panels": panels,
        "passes": min(*panels, float(lo)) > 0,
    }


def tests(values, n):
    stats = {k: interval(v, n) for k, v in values.items()}
    return {"tests": stats, "passes": all(v["passes"] for v in stats.values())}


def single(x, k, n):
    a = x["put_" + k]
    b = x["relay"] - x["hold_" + k]
    return tests(
        {
            "put": a,
            "loss": b,
            "put_net": a - abs(x["noise_" + k]),
            "loss_net": b - abs(x["relay"] - x["sham_" + k]),
        },
        n,
    )


def measure(x):
    results = {k: single(x, k, len(p.SINGLES)) for k in p.SINGLES}
    for k, members in p.GROUPS.items():
        hold = x["hold_" + k]
        results[k] = tests(
            {
                "put": x["put_" + k],
                "loss": x["relay"] - hold,
                **{"over_" + s: x["hold_" + s] - hold for s in members},
            },
            1,
        )
        results[k]["remaining"] = rc.stats(hold)
    return results


def verdict(rows, scores, metric, keys):
    result = common.summaries(rows, scores, metric)
    refs = all(t["passes"] for t in result.values())
    supported = {
        k: all(c["tests"][k]["passes"] for t in result.values() for c in t["cells"])
        for k in keys
    }
    return result | {
        "reference": refs,
        "conditional": supported,
        "passed": [k for k in keys if refs and supported[k]],
    }


def report(out):
    sites = p.selected(out.parent)
    errors = [op + "_" + k for op in ("noise", "sham") for k in p.SINGLES]
    rows, scores, _, meta = common.read(out, p, FROZEN, errors)
    return (
        meta
        | {"sites": sites}
        | verdict(rows, scores, measure, (*p.SINGLES, *p.GROUPS))
    )


if __name__ == "__main__":
    common.project.main(p.NAME, report)
