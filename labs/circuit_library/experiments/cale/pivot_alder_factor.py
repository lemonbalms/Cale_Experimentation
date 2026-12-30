"""Exact five-write attribution and counterfactual tests of the 38 to 39 path."""

from functools import lru_cache
from math import comb, factorial

import numpy as np

from experiments.cale import pivot_alder as p
from experiments.cale import pivot_oak_report as oak
from experiments.cale.causal_stats import check

BUNDLES = {"carry": 1, "shared": 2, "experts": 4, "mlp38": 6}
NAMES = ("protected", "plus", "minus")


@lru_cache(maxsize=8192)
def tail(yes, no):
    # Avoid rounding a small probability by subtracting from one.
    n = yes + no
    if no > yes:
        return (2**n - sum(comb(n, k) for k in range(yes))) / 2**n
    return sum(comb(n, k) for k in range(no + 1)) / 2**n


class Family(oak.Family):
    def test(self, name, a, b=0):
        diff = (a > b).astype(int) - (a < b).astype(int)
        check(
            name not in self.tests and diff.shape in ((96,), (960,)), "test inventory"
        )
        yes, no = int((diff > 0).sum()), int((diff < 0).sum())
        blocks = diff.reshape(4, -1).sum(1).tolist()
        prob = tail(yes, no)
        ok = min(blocks) > 0 and prob < 0.025 / p.FAMILY
        self.tests[name] = {
            "for": yes,
            "against": no,
            "blocks": blocks,
            "p": prob,
            "pass": ok,
        }
        return ok


def shapley(z):
    """Return sums over 120 permutations, to preserve exact equality at ties."""
    check(z.shape == (96, 2, 32, 3), "five factors")
    result = {}
    for key, bit in p.BITS.items():
        total = np.zeros_like(z[:, :, 0])
        for j in range(32):
            if not j & bit:
                n = j.bit_count()
                total += (z[:, :, j | bit] - z[:, :, j]) * (
                    factorial(n) * factorial(4 - n)
                )
        result[key] = total
    check(
        np.array_equal(sum(result.values()), 120 * (z[:, :, 31] - z[:, :, 0])),
        "Shapley closure",
    )
    return result


def impact(y):
    return y[..., 2:3] - y[..., 9:12]


def summary(f, y):
    # Reconstruct a strict top-one comparison against the whole vocabulary.
    alt = y[..., 5]
    high = y[..., 7]
    lower = y[..., 8]
    truth = f["truth"][:, :, None]
    first = np.minimum(4, f["truth"] - 32)
    answer = np.take_along_axis(y, first[:, :, None, None], axis=-1)[..., 0]
    out = {}
    for label, col in zip(("original", *NAMES), (2, 9, 10, 11), strict=True):
        c = y[..., col]
        lead = np.where(
            truth == 34,
            c - high,
            answer - np.maximum(c, np.where(alt == truth, lower, high)),
        )
        win = np.where(c > high, 34, np.where((high > lower) & (c < high), alt, -1))
        check(np.array_equal(lead > 0, win == truth), "exact margin")
        out[label] = {
            "wins": oak.total(win == truth),
            "ties": oak.total(win < 0),
            "lead": oak.mean(lead),
            "C": oak.mean(c),
            "gap": oak.mean(c - y[..., 0]),
        }
    return out


def decompose(grid):
    f = impact(grid["frozen"])
    g = impact(grid["recomputed"])
    results = {"shapley": shapley(f)}
    for name, z in (("held", f), ("replay", g)):
        # Controlled 38-only contrasts keep *both* 39 writes native.
        stop = 7
        values = {}
        for k, bit in BUNDLES.items():
            values[k + ".alone"] = z[:, :, bit] - z[:, :, 0]
            values[k + ".last"] = z[:, :, stop] - z[:, :, stop ^ bit]
        results[name] = values
    results["detail"] = {
        "drop": f[:, :, 31],
        "native": f[:, :, 0],
        "corrected": f[:, :, 31] - f[:, :, 0],
        "only404": g[:, :, 8] - g[:, :, 0],
        "fixed38": f[:, :, 7] - f[:, :, 0],
    }
    for k, bit in p.BITS.items():
        results["detail"][k + ".alone"] = f[:, :, bit] - f[:, :, 0]
        results["detail"][k + ".last"] = f[:, :, 31] - f[:, :, 31 ^ bit]
    return results


def evaluate(frame, k, valid):
    keys = (k, k + ".plus", k + ".minus")
    grid = frame["factor"]
    z, up, down = (decompose(grid[q]) for q in keys)
    family = Family()
    verdict = {}
    for group in ("shapley", "held", "replay"):
        for name, matrix in z[group].items():
            key = group + "." + name
            treated = matrix[:, 1, 0]
            controls = {
                "zero": 0,
                "row.plus": matrix[:, 1, 1],
                "row.minus": matrix[:, 1, 2],
                "up.plus": up[group][name][:, 1, 0],
                "up.minus": down[group][name][:, 1, 0],
            }
            passes = {}
            for suffix, sign in (("positive", 1), ("negative", -1)):
                tests = [
                    family.test(f"{key}.{suffix}.{ref}", sign * treated, abs(ctrl))
                    for ref, ctrl in controls.items()
                ]
                passes[suffix] = valid and all(tests)
            verdict[key] = passes
            if group == "shapley":
                for q, other in z[group].items():
                    if name != q:
                        family.test(key + ".over." + q, treated, other[:, 1, 0])
    check(len(family.tests) == 230, "path family")

    def readings(obj):
        return {
            group: {
                name: oak.mean(y / (120 if group == "shapley" else 1))
                for name, y in values.items()
            }
            for group, values in obj.items()
        }

    return {
        "eligible": valid,
        "tests": family.tests,
        "verdict": verdict,
        "impacts": {
            name: readings(obj) for name, obj in zip(keys, (z, up, down), strict=True)
        },
        "states": {name: summary(frame, y) for name, y in grid[k].items()},
        "live": {name: oak.mean(oak.loss(frame, k, "live", name)) for name in NAMES},
        "restore404": {
            name: oak.mean(oak.effect(frame, k, "live", name)) for name in NAMES
        },
    }
