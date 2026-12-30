"""Partition the scan contribution and test single value positions against omission."""

import itertools
import json

import numpy as np

from experiments.cale import pivot_arrow_report as r
from experiments.cale import pivot_deposit as p
from experiments.cale.causal_stats import check

KEYS = ("turn", *map(str, p.POSITIONS))


def validate(row, i):
    check(
        set(row) == {"scores", "delta", "turns"}
        and set(row["scores"]) == set(row["delta"]) == set(p.ARMS)
        and set(row["turns"]) == set(KEYS),
        "409 interventions",
    )
    for name, sc in row["scores"].items():
        r.base.r.screen.validate(sc)
        d = r.base.r.numbers(row["delta"][name], (64,))
        if name == r.NATIVE:
            check(not d.any(), "unchanged head")
        if name == r.FULL:
            check(np.allclose(d[::2], -d[1::2], atol=1e-10, rtol=0), "swap")
    for g in row["turns"].values():
        r.validate_gram(g, (64,))


def diagnose(field):
    data = {k: r.turns(field("turns", k)) for k in KEYS}
    oriented = {k: (field("delta", k).mean(0) * [-1, 1]).tolist() for k in p.ARMS}
    return {"controls": data, "signed": oriented}


def shapley(y):
    effects = {"Q": 0, "K": 0, "V": 0}
    for order in itertools.permutations(enumerate(effects)):
        current = 0
        for i, name in order:
            new = current | (1 << i)
            effects[name] = (
                effects[name] + (y[str(new)] - (y[str(current)] if current else 0)) / 6
            )
            current = new
    check(
        np.allclose(sum(effects.values()), y["7"], rtol=0, atol=1e-9), "shapley total"
    )
    return effects


def contrasts(y):
    phi = shapley(y)
    a, b, z = y["4"], y["3"], y["7"]
    out = {
        **phi,
        "v_q": phi["V"] - phi["Q"],
        "v_k": phi["V"] - phi["K"],
        "plus": a - y["turn_plus"],
        "minus": a - y["turn_minus"],
        "retained": a - 0.8 * z,
        "hi": 0.2 * z - b,
        "lo": 0.2 * z + b,
        "scan": z,
        "move": a,
        "conditional": z - b,
    }
    for i in p.POSITIONS:
        prefix = f"{i}."
        one, rest = y[prefix + "single"], y[prefix + "omit"]
        tests = {
            "one": one,
            "drop": a - rest,
            "plus": one - y[prefix + "plus"],
            "minus": one - y[prefix + "minus"],
            "retained": one - 0.8 * a,
            "hi": 0.2 * a - rest,
            "lo": 0.2 * a + rest,
        }
        out.update({prefix + k: v for k, v in tests.items()})
    check(len(out) == 76, "scan tests")
    return out


def decide(tests, controls, eligible, refs):
    def ok(names):
        return r.passed(tests, [m + "." + k for k in names for m in ("loss", "cue")])

    value = (
        eligible
        and controls["turn"]
        and ok(["scan", "move", "conditional", "plus", "minus"])
    )
    result = {
        "value": value,
        "relative": value and ok(["retained", "hi", "lo"]),
        "largest": value and ok(["V", "v_q", "v_k"]),
        "specific": value and refs and ok(["JE", "AC"]),
    }
    sites = {}
    for key in KEYS[1:]:
        site = (
            value
            and controls[key]
            and ok([key + "." + k for k in ("one", "drop", "plus", "minus")])
        )
        sites[key] = {
            "site": site,
            "relative": site and ok([key + "." + k for k in ("retained", "hi", "lo")]),
        }
    return result, sites


def analyze(rows, group, frame, j):
    def pair(n):
        return [rows[n * 8 + frame + i][1] for i in range(2)]

    def matched(n, tag=None):
        start = n * 8 + 4 * (frame // 4)

        def valid(v):
            return (
                v["baseline"]["eligible"]
                if tag is None
                else v["controls"][tag]["group"]["matched"]
            )

        return all(valid(rows[k][0]) for k in range(start, start + 4))

    y = pair(group)
    terms = {}
    means = {}
    for m in ("loss", "cue", "lead"):
        effect = r.at(y, m, j)
        means[m] = {key: float(x.mean()) for key, x in effect.items()}
        if m == "lead":
            continue
        arm = contrasts(effect)
        if group == 0:
            for n, tag in ((1, "JE"), (2, "AC")):
                arm[tag] = effect["4"] - r.at(pair(n), m, j)["4"]
        terms.update({m + "." + k: x for k, x in arm.items()})
    tests = r.assess(terms, p.FAMILY)
    controls = {k: matched(group, k) for k in KEYS}
    eligible = matched(group)
    refs = group == 0 and all(matched(n) and matched(n, "turn") for n in (1, 2))
    verdict, sites = decide(tests, controls, eligible, refs)
    return {
        "means": means,
        "tests": tests,
        "strict": r.stop_tests(y, j, p),
        "eligible": eligible,
        "controls": controls,
        "references": refs,
        "verdict": verdict,
        "sites": sites,
    }


def main(root=p.ROOT):
    return r.replay(root, p, "deposit", 409, validate, analyze, 8192, diagnose)


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
