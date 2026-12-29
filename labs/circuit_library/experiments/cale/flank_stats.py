"""Paired factorial contrasts. One sampling unit is always a list."""

import numpy as np

from experiments.cale import flank_plan as p
from experiments.cale import tandem_report as t
from experiments.cale.causal_stats import check

BASE = np.array([0, 2, 8, 10])
SIDES = ("receiver", "source", "neither", "aligned")


def pick(pair, c, r, d):
    """Rows retain digit order and request. The donor is selected by r XOR d."""
    return pair[int(r != d)][:, :, BASE + c + 4 * r]


def contrast(pair, side):
    v = lambda c, r, d: pick(pair, c, r, d)
    if side == "receiver":
        return np.stack([v(0, 1, d) - v(0, 0, d) for d in (0, 1)], 2)
    if side == "source":
        return np.stack([v(1, r, 0)[:, 1] - v(1, r, 1)[:, 1] for r in (0, 1)], 1)
    check(side in ("aligned", "neither"), "unknown side")
    k = int(side == "neither")
    return v(1, k, k) - v(0, k, k)


class Bounds:
    """Cache identical columns without merging any experimental cells."""

    def __init__(self):
        self.cache = {}

    def __call__(self, x):
        a = np.ascontiguousarray(x, dtype=np.float64).reshape(96, -1)
        check(np.isfinite(a).all() and a.shape[1] in (8, 16, 32), "contrast dimensions")
        tags = [v.tobytes() for v in a.T]
        missing = {}
        for key, col in zip(tags, a.T, strict=True):
            if key in self.cache or key in missing:
                continue
            if (col == col[0]).all():
                self.cache[key] = float(col[0])
            else:
                missing[key] = col
        if missing:
            values = t.r.weights() @ np.stack(list(missing.values()), axis=1)
            low = np.quantile(values, t.r.CUTOFF, axis=0)
            self.cache.update(zip(missing, low.tolist(), strict=True))
        estimates = np.array([self.cache[tag] for tag in tags])
        panels = a.reshape(4, 24, -1).mean(1).min(0)
        ok = (estimates > 1e-12) & (panels > 0)
        return {
            "pass": bool(ok.all()),
            "n": len(tags),
            "passing": int(ok.sum()),
            "mean": float(a.mean()),
            "panel": float(panels.min()),
            "lower": float(estimates.min()),
            "failed": np.flatnonzero(~ok).tolist(),
            "cell_means": a.mean(0).round(8).tolist(),
            "cell_lower": estimates.round(8).tolist(),
        }


def check_term(bound, values, other=None):
    a, n0, n1 = values
    tests = {"raw": bound(a), "n0": bound(a - abs(n0)), "n1": bound(a - abs(n1))}
    if other is not None:
        tests["other"] = bound(a - abs(other))
    return {"pass": all(v["pass"] for v in tests.values()), "tests": tests}


def order(values, layout, side):
    def delta(site, arm="live"):
        return contrast([values[t.lookup(d, site, layout, arm)] for d in p.MASKS], side)

    native = contrast([values["base"]] * 2, side)
    real = delta("both")
    return np.stack(
        [
            real,
            real - native,
            delta("both", "n0") - native,
            delta("both", "n1") - native,
            delta("other") - native,
        ]
    )


def direction(bound, a, metric, equivalence):
    raw, adjusted, n0, n1, other = a
    result = {
        k: check_term(bound, (v, n0, n1), other)
        for k, v in (("raw", raw), ("adjusted", adjusted))
    }
    result["pass"] = result["raw"]["pass"] and result["adjusted"]["pass"]
    if equivalence:
        eps = 0.5 if metric == "score" else 0.05
        terms = {
            key: [bound(eps + v), bound(eps - v)]
            for key, v in (("raw", raw), ("adjusted", adjusted))
        }
        result["equivalence"] = {
            "pass": all(v["pass"] for group in terms.values() for v in group),
            "terms": terms,
        }
    return result


def levels(values, layout, d):
    native = values["base"]

    def level(arm):
        tag, digit, joint = [values[t.lookup(d, s, layout, arm)] for s in p.SITES]
        return np.stack(
            [
                native - tag,
                native - digit,
                joint - tag,
                joint - digit,
                native + joint - tag - digit,
            ]
        )

    return np.stack([level(a) for a in ("live", "n0", "n1")]), native - values[
        t.lookup(d, "other", layout)
    ]


def evaluate(pair, layout, metric):
    bound = Bounds()
    sides = {}
    for side in SIDES:
        early, late = [order(v, layout, side) for v in pair]
        sides[side] = {
            key: direction(
                bound, val, metric, side in ("receiver", "source") and key != "decrease"
            )
            for key, val in (("19", early), ("23", -late), ("decrease", early - late))
        }
    joint = {}
    for d in p.MASKS:
        terms = {}
        records = []
        for cut, v in zip(p.LAYERS, pair, strict=True):
            tests, other = levels(v, layout, d)
            records.append(tests[:, -1])
            checks = {
                k: check_term(bound, tests[:, j], other if j < 2 else None)
                for j, k in enumerate(
                    ("tag", "digits", "add_digits", "add_tag", "interaction")
                )
            }
            terms[str(cut)] = {
                "pass": all(v["pass"] for v in checks.values()),
                "tests": checks,
            }
        terms["decrease"] = check_term(bound, records[0] - records[1])
        joint[d] = terms
    return {"sides": sides, "joint": joint}
