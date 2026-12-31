"""Recompute held-out choices and distinguish membership, order, and slot effects."""

import numpy as np

from experiments.cale import pivot_routeatom_verify as audit
from experiments.cale import pivot_routesplit_report as prev
from experiments.cale.causal_stats import check

p, old, stats = audit.p, prev.old, prev.stats
check(p.FAMILY == old.p.FAMILY, "same precommitted threshold")
LANG = prev.LANG
CUTS = ("h2", "h3", *p.PAIRS)
B, F, M = "heads.weights", "heads.fixed", "heads.mix"
ROUTES = (B, "member", "order", F, "altMember", "altOrder")
PAIRINGS = (("member", "order"), ("altMember", "altOrder"))
# Each comparison uses the same eight rank weights in every partial execution.
EDGES = tuple(
    (x, y) for a, b in PAIRINGS for x, y in ((a, B), (F, b), (a, b), (b, B), (F, a))
) + ((F, B),)
LEADS = tuple(("p2", k) for k in CUTS if k != "p2") + (("h2", "h3"), ("h3", "h2"))
TARGETS = (M, "15")
THRESHOLD = 10


def draws():
    rng = np.random.default_rng(p.SEED)
    return np.concatenate(
        [rng.multinomial(96, np.full(96, 1 / 96), size=p.DRAWS) for _ in range(8)],
        axis=1,
    ).astype(float)


def gap(y, mode):
    if mode == "gold":
        return y[..., 9] - y[..., 0]
    check(mode == "BCD", "contrast")
    # Tripled contrast preserves exact ties in the dyadic input scores.
    return 3 * y[..., 9] - y[..., 10:13].sum(-1)


def sparse(z, count):
    # Predict both endpoints using one substitution at a time. Singletons
    # are identities by construction and must not be counted as successes.
    keep = count >= 2
    delta = z["member"] - z[B]
    ref = np.where(keep, delta**2, 0)
    support = (ref > 0).reshape(8, 96).sum(-1)
    ok = bool(support.min() >= THRESHOLD)
    report = {"n": int(keep.sum()), "support": support.tolist(), "eligible": ok}
    tests = {}
    for label, start, end in (("one", B, "member"), ("omit", "member", B)):
        pred = z[start] + sum(z[label + "." + s] - z[start] for s in p.SLOTS)
        error = np.where(keep, (pred - z[end]) ** 2, 0)
        tests[label] = old.sign(ref - 2 * error)
        report[label] = {
            "R": float(1 - error.sum() / ref.sum()) if ref.any() else None,
            "exact": int((keep & (error == 0)).sum()),
            "pass": bool(ok and tests[label]["pass"]),
        }
    return report, tests


def metric(z, count, boot):
    truth = z["15"]
    base = (truth - z["1"]) ** 2
    shift = (truth - z["native"]) ** 2
    general = {k: (z[k] - truth) ** 2 for k in (*p.PREDICT, *ROUTES)}
    tests = {k: old.sign(base - 2 * general[k]) for k in p.PREDICT}
    errors = {k: (z["high." + k] - z["clean." + k]) ** 2 for k in CUTS}
    for k in ("p2", "h2", "h3"):
        tests[k] = old.sign(shift - 2 * errors[k])
    for a, b in LEADS:
        tests[a + ">" + b] = old.sign(errors[b] - errors[a])
    for target in TARGETS:
        loss = {k: (z[k] - z[target]) ** 2 for k in ROUTES}
        for a, b in EDGES:
            tests[f"{a}>{b}@{target}"] = old.sign(loss[b] - loss[a])
    local, subtests = sparse(z, count)
    tests.update(subtests)
    selected = sorted(
        k
        for k, r in tests.items()
        if r["pass"] and (k not in subtests or local["eligible"])
    )
    check(len(tests) == 49, "49 contrasts")
    return {
        "tests": tests,
        "passed": selected,
        "superposition": local,
        "D": old.v.r.values({k: shift - x for k, x in errors.items()}, shift, boot),
        "R": old.v.r.values({k: base - x for k, x in general.items()}, base, boot),
    }


def predictions(bank, win):
    observed = old.identity(bank["15"])
    results = {}
    for k in (*p.PREDICT, *ROUTES, M):
        x = old.identity(bank[k])
        a = old.compare(x == 32, observed == 32, win)
        changed = x != observed
        results[k] = {
            "A": a,
            "exactA": bool(a[0] and not any(a[2:])),
            "wrong": old.appear(changed & win),
            "wrongAll": old.appear(changed),
            "tieChanges": old.appear(changed & ((observed < 0) | (x < 0)) & win),
            "ties": old.appear((x < 0) & win),
            "mae": float(
                np.abs(gap(bank[k], "gold") - gap(bank["15"], "gold"))[win].mean()
            ),
        }
    return results


def lesions(bank, win, induced):
    retained = win & stats.wins(bank["15"])
    rescues, rows = {}, {}
    for k in CUTS:
        before, after = bank["clean." + k], bank["high." + k]
        loss = win & ~stats.wins(before)
        worst = int(loss.reshape(3, 8, 96).sum(-1).max())
        rescued = rescues[k] = induced & stats.wins(after)
        rows[k] = {
            "rescues": old.appear(rescued),
            "loss": old.appear(loss),
            "worst": worst,
            "extra": old.appear(retained & ~stats.wins(after)),
            "remaining": old.appear(induced & (old.identity(after) == 32)),
            "ties": old.appear(win & (old.identity(after) < 0)),
            "correct": [int(stats.wins(y).sum()) for y in (before, after)],
            "safe": bool(worst <= 1 and all(old.eligible(y)["pass"] for y in before)),
        }
    tests = {
        a + ">" + b: old.sign(rescues[a].sum(0) - rescues[b].sum(0)) for a, b in LEADS
    }
    # Disjoint bins. Keys are the rescue bits in the order h2, h3, p2.
    union = {}
    bits = 4 * rescues["h2"] + 2 * rescues["h3"] + rescues["p2"]
    for code in range(8):
        union[format(code, "03b")] = old.appear(induced & (bits == code))
    check(
        sum(k[0] for k in union.values()) == int(induced.sum()),
        "all switches accounted",
    )
    return {"cuts": rows, "tests": tests, "union": union}


def slots(bank, win, touch):
    ids = {k: old.identity(y) for k, y in bank.items()}
    count = touch.sum(-1)
    result = {}
    for j, k in enumerate(p.SLOTS):
        exposed = touch[..., j] & win
        out = {"active": old.appear(exposed)}
        for method, start in (("one", B), ("omit", "member")):
            key = method + "." + k
            effect = np.abs(gap(bank[key], "gold") - gap(bank[start], "gold"))
            out[method] = {
                "shift": float(effect[exposed].sum()),
                "changes": old.appear(exposed & (ids[key] != ids[start])),
                "ties": old.appear(exposed & (ids[key] < 0)),
            }
        result[k] = out
    groups = {}
    for k, mask in (
        ("all", win),
        ("none", win & (count == 0)),
        ("single", win & (count == 1)),
        ("several", win & (count >= 2)),
    ):
        rows = {}
        for key in ROUTES:
            diff = np.abs(gap(bank[key], "gold") - gap(bank[M], "gold"))
            rows[key] = {
                "mae": float(diff[mask].mean()) if mask.any() else None,
                "different": old.appear(mask & (ids[key] != ids[M])),
            }
        groups[k] = {"rows": old.appear(mask), "routes": rows}
    return result, groups


def summarize(y, touch, boot):
    cells = []
    for i, row in enumerate(y):
        bank = dict(zip(p.ARMS, row, strict=True))
        cells.append(
            {
                "eligibility": old.eligible(bank["native"]),
                "metrics": {
                    name: metric(
                        {k: gap(z, name) for k, z in bank.items()},
                        touch[i].sum(-1),
                        boot,
                    )
                    for name in ("gold", "BCD")
                },
            }
        )
    allowed = all(c["eligibility"]["pass"] for c in cells)
    confirmed = (
        set.intersection(
            *(set(m["passed"]) for c in cells for m in c["metrics"].values())
        )
        if allowed
        else set()
    )
    bank = dict(zip(p.ARMS, y.swapaxes(0, 1), strict=True))
    win = stats.wins(bank["native"])
    actual = old.identity(bank["15"])
    induced = win & (actual == 32)
    edits = lesions(bank, win, induced)
    predicted = predictions(bank, win)
    details, groups = slots(bank, win, touch)
    lead = all(k in confirmed for k in ["p2", *("p2>" + k for k in CUTS if k != "p2")])
    return {
        "cells": cells,
        "eligible": allowed,
        "confirmed": sorted(confirmed),
        "correct": [int(win.sum()), int(stats.wins(bank["15"]).sum())],
        "A": old.appear(induced),
        "ties": old.appear(win & (actual < 0)),
        "cohorts": induced.reshape(3, 4, 192).sum((0, 2)).tolist(),
        "lesions": edits,
        "predictions": predicted,
        "pairQualified": lead and edits["cuts"]["p2"]["safe"],
        "rescueLead": allowed
        and all(q["pass"] for k, q in edits["tests"].items() if k.startswith("p2>")),
        "slots": details,
        "groups": groups,
    }


def run(root):
    data, controls, touch, meta = audit.collect(root)
    boot = draws()
    results = {
        k: summarize(data[i : i + 3], touch[i : i + 3], boot)
        for k, i in zip(LANG, (0, 3, 6), strict=True)
    }
    extra = []
    for role, row in zip(p.CHECKS, controls, strict=True):
        bank = dict(zip(p.ARMS, row, strict=True))
        extra.append(
            {
                "role": list(role),
                "counts": {
                    k: [
                        int(stats.wins(bank[k]).sum()),
                        int((old.identity(bank[k]) == 32).sum()),
                    ]
                    for k in (
                        "native",
                        "15",
                        "second.mix",
                        "clean.h2",
                        "clean.h3",
                        "clean.p2",
                        "high.h2",
                        "high.h3",
                        "high.p2",
                    )
                },
            }
        )
    n = sum(
        len(q["lesions"]["tests"])
        + sum(len(m["tests"]) for c in q["cells"] for m in c["metrics"].values())
        for q in results.values()
    )
    check(n == 939 and n < p.FAMILY, "planned family")
    ko = [results[k] for k in ("ko", "ko2")]
    return {
        "tests": n,
        "results": results,
        "controls": extra,
        "replicated": sorted(set.intersection(*(set(q["confirmed"]) for q in ko))),
        "events": {
            k: all(q["eligible"] and q["predictions"][k]["exactA"] for q in ko)
            for k in p.PREDICT
        },
        **meta,
    }


if __name__ == "__main__":
    doc = run(p.ROOT)
    stats.write(p.ROOT / "pivot-routeatom.json", doc)
    print(
        "comparisons",
        doc["tests"],
        "confirmed",
        doc["replicated"],
        "events",
        doc["events"],
    )
    for k, q in doc["results"].items():
        print(
            k,
            q["eligible"],
            q["A"],
            q["predictions"]["second.mix"],
            q["lesions"]["union"],
        )
