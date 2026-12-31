"""Measure mixing, routing, expert output and scoped weight dependence separately."""

from itertools import pairwise

import numpy as np

from experiments.cale import pivot_readstage_report as old
from experiments.cale import pivot_routesplit_verify as v
from experiments.cale.causal_stats import check

p, stats, sign = v.p, old.stats, old.sign
check(p.FAMILY == old.p.FAMILY, "family")
LANG = ("ko", "ko2", "en")
CHAIN = (*pairwise(p.STAGES), ("pre", "exit"))
SITES = p.STAGES + p.ROUTES


def draws():
    rng = np.random.default_rng(p.SEED)
    return np.concatenate(
        [rng.multinomial(96, np.full(96, 1 / 96), size=p.DRAWS) for _ in range(8)],
        axis=1,
    ).astype(float)


def score(z, boot):
    truth = z["15"]
    den = (truth - z["1"]) ** 2
    shift = (truth - z["native"]) ** 2
    erased = {k: (z["high." + k] - z["clean." + k]) ** 2 for k in p.PAIRS}
    suppression = old.v.r.values({k: shift - a for k, a in erased.items()}, shift, boot)
    tests = {"p2": sign(shift - 2 * erased["p2"])}
    for k in p.PAIRS:
        if k != "p2":
            tests["p2>" + k] = sign(erased[k] - erased["p2"])
    estimates = {}
    for name in p.RULES:
        a = {s: z[name + "." + s] for s in SITES}
        errors = {s: (truth - x) ** 2 for s, x in a.items()}
        estimates.update({name + "." + s: den - e for s, e in errors.items()})
        for s, e in errors.items():
            tests[name + "." + s] = sign(den - 2 * e)
        for first, second in CHAIN:
            tests[name + "." + first + ">" + second] = sign(
                errors[second] - errors[first]
            )
        local = {
            s: (a[s] - a["mix"]) ** 2 for s in ("fixed", "weights", "ids", "expert")
        }
        for k in ("fixed", "weights", "ids"):
            tests[name + "." + k + ">expert@mix"] = sign(local["expert"] - local[k])
        for k in ("ids", "weights"):
            tests[name + ".fixed>" + k + "@mix"] = sign(local[k] - local["fixed"])
        tests[name + ".fixed1@mix1"] = sign(
            local["expert"] - (a["fixed1"] - a["mix1"]) ** 2
        )
        tests[name + ".fixed>expert@15"] = sign(errors["expert"] - errors["fixed"])
    check(len(tests) == 64, "per-contrast tests")
    return {
        "D": suppression,
        "R": old.v.r.values(estimates, den, boot),
        "tests": tests,
        "passed": sorted(k for k, q in tests.items() if q["pass"]),
    }


def transitions(routers, formula, rule):
    """Separate expert identity from ordering and from weights by rank."""
    m = routers[rule]
    ids = m[..., 0]
    same = np.stack([routers[k][..., 0] == ids for k in formula])
    membership = np.stack(
        [np.sort(routers[k][..., 0], -1) == np.sort(ids, -1) for k in formula]
    )
    weights = np.stack([routers[k][..., 1] == m[..., 1] for k in formula])
    return ~membership.all((0, -1)), ~same.all((0, -1)), ~weights.all((0, -1))


def behavior(b, routers):
    win = stats.wins(b["native"])
    target = b["15"]
    actual = old.identity(target)
    fail = win & (actual == 32)
    retained = win & stats.wins(target)
    high = b["15"][..., 9] - b["15"][..., 0]
    losses, tests, heads = {}, {}, {}
    for k in p.PAIRS:
        x = b["clean." + k]
        y = b["high." + k]
        off = win & ~stats.wins(x)
        losses[k] = fail & stats.wins(y)
        worst = int(off.reshape(3, 8, 96).sum(-1).max())
        eligible = all(old.eligible(a)["pass"] for a in x)
        heads[k] = {
            "rescued": old.appear(losses[k]),
            "remaining": old.appear(fail & (old.identity(y) == 32)),
            "extraA": old.appear(retained & (old.identity(y) == 32)),
            "ties": int((win & (old.identity(y) < 0)).sum()),
            "new": old.appear(retained & ~stats.wins(y)),
            "cleanLoss": old.appear(off),
            "worst": worst,
            "safe": bool(eligible and worst <= 1),
            "cleanWins": int(stats.wins(x).sum()),
            "shiftWins": int(stats.wins(y).sum()),
        }
    for k in p.PAIRS:
        if k != "p2":
            tests[k] = sign(losses["p2"].sum(0) - losses[k].sum(0))
    stages = {}
    for rule, formula in p.RULES.items():
        results = {}
        gap = {}
        for site in SITES:
            pred = b[rule + "." + site]
            seen = old.identity(pred)
            gap[site] = pred[..., 9] - pred[..., 0]
            results[site] = {
                "A": old.compare(seen == 32, actual == 32, win),
                "mismatch": old.appear((seen != actual) & win),
                "ties": int((win & (seen < 0)).sum()),
                "mae": float(np.abs(gap[site] - high)[win].mean()),
            }
        changed, rank, weights = transitions(routers, formula, rule)
        check(not (changed & ~rank).any(), "membership implies different indices")
        for key, flag in (
            ("ids", rank),
            ("weights", weights),
            ("fixed", rank | weights),
        ):
            check(
                np.array_equal(b[rule + "." + key][~flag], b[rule + ".expert"][~flag]),
                "identical route equals original",
            )
        groups = {}
        for lab, mask in (
            ("all", win),
            ("changed", win & changed),
            ("reordered", win & rank & ~changed),
            ("same", win & ~rank),
        ):
            group = {
                "rows": old.appear(mask),
                "weightChanges": old.appear(mask & weights),
            }
            for k in ("expert", "ids", "weights", "fixed", "fixed1"):
                diff = gap[k] - gap["mix1" if k == "fixed1" else "mix"]
                group[k] = float(np.abs(diff)[mask].mean()) if mask.any() else None
            groups[lab] = group
        stages[rule] = {"rows": results, "groups": groups}
    return {
        "correct": int(win.sum()),
        "after": int(stats.wins(target).sum()),
        "cases": old.appear(fail),
        "cohorts": fail.reshape(3, 4, 192).sum((0, 2)).tolist(),
        "ties": int((win & (actual < 0)).sum()),
        "restored": {
            k: old.appear(fail & stats.wins(b[k])) for k in ("9", "13", "8", "7")
        },
        "heads": heads,
        "tests": tests,
        "stages": stages,
    }


def summarize(rows, routing, boot):
    bank = dict(zip(p.ARMS, rows.swapaxes(0, 1), strict=True))
    router = dict(zip(v.KEYS, routing.swapaxes(0, 1), strict=True))
    cells = []
    for z in rows:
        groups = dict(zip(p.ARMS, z, strict=True))
        gold = {k: x[:, 9] - x[:, 0] for k, x in groups.items()}
        bcd = {k: 3 * x[:, 9] - x[:, 10:13].sum(1) for k, x in groups.items()}
        cells.append(
            {
                "eligibility": old.eligible(groups["native"]),
                "metrics": {"gold": score(gold, boot), "BCD": score(bcd, boot)},
            }
        )
    allowed = all(c["eligibility"]["pass"] for c in cells)
    common = (
        set.intersection(
            *(set(m["passed"]) for c in cells for m in c["metrics"].values())
        )
        if allowed
        else set()
    )
    result = behavior(bank, router)
    score_lead = all(
        k in common for k in ["p2", *("p2>" + k for k in p.PAIRS if k != "p2")]
    )
    return {
        "eligible": allowed,
        "confirmed": sorted(common),
        "scoreAndPreservation": score_lead and result["heads"]["p2"]["safe"],
        "choiceLead": allowed and all(t["pass"] for t in result["tests"].values()),
        "cells": cells,
        "behavior": result,
    }


def run(root):
    inputs, controls, routes, audit = v.collect(root)
    boot = draws()
    results = {
        k: summarize(inputs[i : i + 3], routes[i : i + 3], boot)
        for k, i in zip(LANG, (0, 3, 6), strict=True)
    }
    extra = []
    for role, z in zip(p.CHECKS, controls, strict=True):
        b = dict(zip(p.ARMS, z, strict=True))
        extra.append(
            {
                "role": role,
                "counts": {
                    k: [
                        int(stats.wins(b[k]).sum()),
                        int((old.identity(b[k]) == 32).sum()),
                    ]
                    for k in ("native", "15", "clean.p2", "high.p2")
                },
            }
        )
    tests = sum(
        len(q["behavior"]["tests"])
        + sum(len(m["tests"]) for c in q["cells"] for m in c["metrics"].values())
        for q in results.values()
    )
    check(tests == 1197 and tests < p.FAMILY, "coverage")
    return {
        "tests": tests,
        "results": results,
        "controls": extra,
        "replicated": sorted(
            set(results["ko"]["confirmed"]) & set(results["ko2"]["confirmed"])
        ),
        **audit,
    }


if __name__ == "__main__":
    doc = run(p.ROOT)
    stats.write(p.ROOT / "pivot-routesplit.json", doc)
    for k, q in doc["results"].items():
        print(
            k,
            q["eligible"],
            q["scoreAndPreservation"],
            q["choiceLead"],
            q["behavior"]["cases"],
        )
