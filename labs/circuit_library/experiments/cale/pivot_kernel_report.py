"""Estimate contributions of four taps and verify a prespecified final head projection."""

import json
from itertools import permutations

import numpy as np

from experiments.cale import pivot_kernel as p
from experiments.cale import pivot_stencil_report as s
from experiments.cale.causal_stats import check


def contributions(values):
    z = {bit: 0 for bit in p.SINGLES}
    for order in permutations(p.SINGLES):
        seen = 0
        for bit in order:
            z[bit] = z[bit] + (values[seen | bit] - values[seen]) / 24
            seen |= bit
    check(np.allclose(sum(z.values()), values[15], atol=1e-9, rtol=0), "decomposition")
    return z


def control(y, key, x):
    return {
        key: x,
        **{key + "." + sense: x - y[key + "." + sense] for sense in ("plus", "minus")},
    }


def contrasts(y):
    out = control(y, "all", y["all"])
    out.update(s.block_terms(y, "pair", y["all"]))
    a, b, d = y["61.15"], y["63.15"], y["pair.only"]
    out.update(add61=d - b, add63=d - a, joint=d - a - b, opposite=a + b - d)
    out.update({"split." + k: v for k, v in s.r.split_terms(y | {s.r.FULL: d}).items()})
    for j in p.SLOTS:
        values = [0] + [y[f"{j}.{i}"] for i in range(1, 16)]
        phi = contributions(values)
        full = values[15]
        out.update(control(y, f"{j}.15", full))
        for bit in p.SINGLES:
            key = f"{j}.{bit}"
            a, b = values[bit], values[15 ^ bit]
            out.update(control(y, key, a))
            out[key + ".drop"] = full - b
            out[key + ".phi"] = phi[bit]
            out[key + ".retain"] = a - 0.8 * full
            out[key + ".upper"] = 0.2 * full - b
            out[key + ".lower"] = 0.2 * full + b
            for alt in p.SINGLES:
                if bit != alt:
                    out[key + ".over." + str(alt)] = phi[bit] - phi[alt]
    check(len(out) == 125, "411 tests")
    return out


def decide(tests, controls, eligible):
    def ok(*args):
        return s.passed(tests, *args)

    def ready(key):
        return eligible and controls[key] and ok(key, key + ".plus", key + ".minus")

    verdict = {"all": ready("all")}
    sites = {"pair": s.site(tests, "pair", verdict["all"] and controls["pair"])}
    for j in p.SLOTS:
        active = ready(f"{j}.15")
        verdict[str(j)] = active
        for bit in p.SINGLES:
            k = f"{j}.{bit}"

            def passes(*names, tag=k):
                return ok(*(tag + "." + name for name in names))

            effect = active and ready(k) and passes("drop", "phi")
            sites[k] = {
                "effect": effect,
                "relative": effect and passes("retain", "upper", "lower"),
                "largest": effect
                and all(
                    controls[f"{j}.{i}"] and passes("over." + str(i))
                    for i in p.SINGLES
                    if i != bit
                ),
            }
    pair = sites["pair"]["effect"]
    for key in ("add61", "add63", "joint", "opposite"):
        verdict[key] = pair and all(controls[f"{j}.15"] for j in p.SLOTS) and ok(key)

    def split(*names):
        return ok(*("split." + name for name in names))

    via = (
        pair
        and controls["axis"]
        and controls["back"]
        and split(
            "whole",
            "axis",
            "back",
            "dominance",
            "front_plus",
            "front_minus",
            "back_plus",
            "back_minus",
        )
    )
    verdict["via"] = via
    verdict["relative"] = via and split("retained", "bound_hi", "bound_lo")
    verdict["equivalent"] = via and split(
        "eq_axis_pos", "eq_axis_neg", "eq_rest_pos", "eq_rest_neg"
    )
    for key in ("interaction_pos", "interaction_neg"):
        verdict[key] = via and split(key)
    return verdict, sites


def main(root=p.ROOT):
    return s.replay(root, p, "kernel", 411, 12144, contrasts, decide)


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
