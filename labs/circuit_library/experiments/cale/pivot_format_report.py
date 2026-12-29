"""Report each layout's unedited gate before any token or position contrast."""

import json
import sys
from functools import partial

import numpy as np

from experiments.cale import pivot_format as p
from experiments.cale import pivot_pair_report as base
from experiments.cale import trio_stats
from experiments.cale.causal_stats import check


def audit(checks, key):
    z = np.asarray(checks, float)
    check(z.shape == (96, 4, 4, 2) and np.isfinite(z).all() and (z >= 0).all(), "norms")
    if key == "fixed":
        check(
            np.allclose(
                z[:, :, 0] ** 2 + z[:, :, 1] ** 2,
                z[:, :, 2] ** 2,
                rtol=1e-5,
                atol=1e-10,
            ),
            "pair norm",
        )
    else:
        check(
            np.allclose(
                z[:, :, 0] ** 2 + z[:, :, 1] ** 2,
                z[:, :, 2] ** 2 + z[:, :, 3] ** 2,
                rtol=1e-5,
                atol=1e-10,
            ),
            "partition",
        )
    return {
        code: {
            k: {"min": z[:, i, j].min(0).tolist(), "mean": z[:, i, j].mean(0).tolist()}
            for j, k in enumerate(p.sites(key, code))
        }
        for i, code in enumerate(p.LAYOUTS)
    }


def verdict(key, gates, tests):
    check(len(tests) == 128, "family")
    res = {}
    for l in p.p.timing.PROMPTS:
        for t in range(2):

            def ok(name, l=l, t=t):
                return all(
                    tests[f"{l}.{name}.{t}.{m}"]["pass"] for m in p.p.timing.METRICS
                )

            d = {}
            for c in p.LAYOUTS:
                g = gates[l][c]["pass"] and ok(c + ".abs") and ok(c + ".full")
                d[c + ".base"] = g
                for k in ("pair",) if key == "fixed" else ("lf", "space"):
                    d[c + "." + k] = g and ok(c + "." + k)
            if key == "fixed":
                valid = all(d[c + ".base"] for c in p.LAYOUTS)
                d["all_pair"] = all(d[c + ".pair"] for c in p.LAYOUTS)
                for s in ("first", "second"):
                    for y in ("lf", "tab"):
                        label = s + "." + y
                        d[label] = valid and ok(label)
            else:
                d["all_lf"] = all(d[c + ".lf"] for c in p.LAYOUTS)
                d["all_space"] = all(d[c + ".space"] for c in p.LAYOUTS)
                d["front"] = d["00.lf"] and d["11.space"]
                d["back"] = d["00.space"] and d["11.lf"]
            res.update({f"{l}.{k}.{t}": v for k, v in d.items()})
    return res


def grade(data, details, key):
    tests = trio_stats.evaluate(p.terms(key, data))
    gates = {
        l: {c: base.gate(x[c + ".clean"]) for c in p.LAYOUTS} for l, x in data.items()
    }
    return {
        "gate": gates,
        "norms": details,
        "tests": tests,
        "verdict": verdict(key, gates, tests),
        "scores": {l: base.rr.summarize(x) for l, x in data.items()},
    }


def main(key, root=p.p.ROOT):
    spec = p.Study(key)
    return base.assemble(
        root, spec, key, partial(audit, key=key), partial(grade, key=key)
    )


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1]), indent=2, allow_nan=False))
