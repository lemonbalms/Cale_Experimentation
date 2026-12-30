"""Disentangle answer restoration, routed computation, mixture choice and gain."""

import json
from math import factorial

import numpy as np

from experiments.cale import pivot_grove as p
from experiments.cale import pivot_grove_data as d
from experiments.cale.causal_stats import check
from experiments.cale.pivot_elm_report import tally
from experiments.cale.pivot_lyra_report import Family


def diff(x):
    return x[:, 1] - x[:, 0]


def permutation_sum(gaps):
    check(gaps.shape == (16, 96, 2), "factor shape")
    totals = {}
    for name, bit in p.BITS.items():

        def term(i, bit=bit):
            k = i.bit_count()
            return (gaps[i | bit] - gaps[i]) * factorial(k) * factorial(3 - k)

        totals[name] = sum(term(i) for i in range(16) if not i & bit)
    check(
        np.array_equal(sum(totals.values()), 24 * (gaps[15] - gaps[0])), "Shapley sum"
    )
    return totals


def transitions(a, b):
    # a is clamped, b is reopened. C and T are restricted to native strict wins.
    return {
        k: x.sum(0).tolist()
        for k, x in {
            "restored": a["T"] & b["C"],
            "persist": a["T"] & b["T"],
            "other": a["T"] & ~(b["C"] | b["T"]),
            "new": ~a["T"] & b["T"],
            "reverse": a["C"] & b["T"],
        }.items()
    }


def effects(a, b):
    z = b["gap"] - a["gap"]
    return {
        "Y": z[:, 1],
        "diff": diff(z),
        "correct": b["C"][:, 1].astype(int) - a["C"][:, 1],
        "suppress": a["T"][:, 1].astype(int) - b["T"][:, 1],
    }


def contrast(a, b):
    t = Family()
    for k, v in effects(a, b).items():
        t.both(k, v, 0)
    return {
        "gap": (b["gap"] - a["gap"]).mean(0).tolist(),
        "transitions": transitions(a, b),
        "tests": t.tests,
    }


def guard(tests, checks, metric, valid):
    def good(side):
        return all(checks[metric + "." + side + s]["pass"] for s in p.SUFFIXES[1:])

    down = valid and tests[metric + ".more"]["pass"] and good("down")
    up = down and good("up")
    return {
        "block": bool(down),
        "input": bool(up),
        "task": bool(up and checks[metric + ".first"]["pass"]),
    }


def block(last, first, key, j, name, bit):
    mask = str(15 ^ bit)

    def get(x, k, m):
        return x["arms"][k][m][j]

    def response(x, k):
        return get(x, k, "15")["gap"] - get(x, k, mask)["gap"]

    a, b = get(last, key, mask), get(last, key, "15")
    y = response(last, key)
    off = contrast(a, b)
    alone = contrast(get(last, key, "0"), get(last, key, str(bit)))
    controls = {"first": response(first, key)}
    for side in p.SUFFIXES[1:]:
        controls["up" + side] = response(last, key + side)
        controls["down" + side] = b["gap"] - get(last, key, name + side)["gap"]
    test = Family()
    for k, x in controls.items():
        test.test("Y." + k, y[:, 1], x[:, 1])
        test.test("diff." + k, diff(y), diff(x))
    valid = all(
        x["eligibility"]["eligible"]
        and x["controls"][key]["input"]["valid"]
        and x["controls"][key]["remove"][name]["group"]["matched"]
        for x in (last, first)
    )
    first_n = int(first["native"]["correct"][:, 1].sum())
    kept = [int(get(first, key, m)["C"][:, 1].sum()) for m in (mask, "15")]
    valid = valid and min(kept) >= 0.95 * first_n
    criteria = {k: guard(off["tests"], test.tests, k, valid) for k in ("Y", "diff")}
    return {
        "valid": bool(valid),
        "first_kept": kept,
        "drop": off,
        "alone": alone,
        "controls": {k: v.mean(0).tolist() for k, v in controls.items()},
        "tests": test.tests,
        "criteria": criteria,
    }


def study(last, first, key, j):
    arms = {k: v[j] for k, v in last["arms"][key].items()}
    gaps = np.stack([arms[m]["gap"] for m in p.CORNERS])
    order = {}
    for name, x in permutation_sum(gaps).items():
        t = Family()
        for k, z in (("X", x[:, 0]), ("Y", x[:, 1]), ("diff", diff(x))):
            t.both(k, z, 0)
        order[name] = {"mean": (x.mean(0) / 24).tolist(), "tests": t.tests}
    # Difference in removal effects (value minus gain) equals the 8 -> 7 contrast.
    return {
        "value_over_gain": contrast(arms["8"], arms["7"]),
        "order": order,
        "blocks": {
            k: block(last, first, key, j, k, bit) for k, bit in p.BLOCKS.items()
        },
        "choices": {
            k: {
                "gap": z["gap"].mean(0).tolist(),
                "C": z["C"].sum(0).tolist(),
                "T": z["T"].sum(0).tolist(),
            }
            for k, z in arms.items()
        },
    }


def main(root=p.ROOT):
    jobs, meta = d.load(root)
    frames = {}
    for i in range(1, 24, 2):
        last, first = d.align(jobs, i), d.align(jobs, i - 1)
        key = ".".join([p.GROUPS[i // 8], *p.FRAMES[i % 8][:2]])

        def describe(x):
            return {
                "baseline": x["eligibility"],
                "native": x["native"]["gap"].mean(0).tolist(),
                "controls": x["controls"],
            }

        frames[key] = {
            "last": describe(last),
            "first": describe(first),
            "results": {
                k: {path: study(last, first, k, j) for j, path in enumerate(p.PATHS)}
                for k in p.LEVELS
            },
        }
    count = tally(frames)
    check(
        len(frames) == 12
        and count == 12 * 2 * 2 * (8 + 4 * 6 + 6 * (8 + 8 + 10)) <= p.FAMILY,
        "sign inventory",
    )
    return {**meta, "count": count, "frames": frames}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
