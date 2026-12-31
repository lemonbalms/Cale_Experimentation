"""Bidirectional transfer of the surviving lag and current inputs at row 62."""

from math import comb

import numpy as np

from experiments.cale import pivot_lagflow_verify as v
from experiments.cale import pivot_lagtap_report as ref
from experiments.cale import pivot_readsplit_interaction as effects
from experiments.cale.causal_stats import check

p, base, stats = v.p, ref.base, ref.stats
values = ref.w.r.values
check(p.FAMILY == ref.p.FAMILY, "threshold")


def average(score):
    seq = [score[f"m{i}"]["value"] for i in range(16)]
    result = [
        sum(
            (seq[m | bit] - seq[m]) / (4 * comb(3, m.bit_count()))
            for m in range(16)
            if not m & bit
        )
        for bit in (1, 2, 4, 8)
    ]
    check(seq[0] == 0 and abs(sum(result) - seq[-1]) < 1e-9, "efficiency")
    return result


def vector(home, target, cases):
    g = target - home
    den = (g * g).sum()
    norm = np.linalg.norm
    check(den > 0, "direction")
    z = {k: x - home for k, x in cases.items()}

    def projection(a):
        return float((g * a).sum() / den)

    def ratio(a):
        return float(norm(a) / np.sqrt(den))

    def geometry(a, b, both):
        x, y = z[a], z[b]
        joint = z[both]
        u = norm(x) * norm(y)
        return {
            "interaction": ratio(joint - x - y),
            "cosine": float((x * y).sum() / u) if u else None,
            "projectedInteraction": projection(joint - x - y),
        }

    return {
        "projection": {k: projection(x) for k, x in z.items()},
        "lagCurrent": geometry("m5", "m10", "m15"),
        "keyValue": geometry("key", "value", "lag"),
        "layers": geometry("layer36", "m4", "lag"),
        "propagation": ratio(z["lag"] - z["m5"]),
    }


def direction(home, goal, arms, draws):
    result = {}
    routes = {k: arms[k] for k in (*p.FROZEN, *p.FREE)}
    tests = {}
    for name, target in (("natural", goal), ("row", arms["m15"])):
        den = stats.count((target - home) ** 2)
        gain = {k: den - stats.count((x - target) ** 2) for k, x in routes.items()}
        scores = values(gain, den, draws)
        result[name] = {
            "scores": scores,
            "sse": float(den.sum()),
            "average": average(scores),
            "geometry": vector(home, target, routes),
        }
        for a, b in (("m5", "m10"), ("m10", "m5")):
            tests[name + a] = {
                "over": ref.sign(2 * gain[a] - den),
                "under": ref.sign(den - 2 * gain[b]),
                "lead": ref.sign(gain[a] - gain[b]),
            }
        tests[name + "lag"] = {
            "over": ref.sign(2 * gain["lag"] - den),
            "turn": ref.sign(gain["lag"] - gain["turn"]),
        }
    result["tests"] = tests
    result["passed"] = sorted(
        k for k, t in tests.items() if all(s["pass"] for s in t.values())
    )
    return result


def paired(home, goal, fwd, rev, draws):
    effect = goal - home
    den = stats.count(effect**2)
    delta = {k: rev[k] - fwd[k] for k in p.PHYSICAL}
    d = {k: den - stats.count(z**2) for k, z in delta.items()}
    t = {k: den - stats.count((z - effect) ** 2) for k, z in delta.items()}
    check((d["reload"] == 0).all() and (t["reload"] == den).all(), "T,D restored")
    # Swapping both directions should reverse the original contrast.
    # 'L -> H' becomes the high outcome and 'H -> L' the low outcome.
    transfer = {
        k: den - stats.count((fwd[k] - rev[k] - effect) ** 2)
        for k in (*p.FROZEN, *p.FREE)
    }
    tests = {k: ref.sign(2 * d[k] - den) for k in p.PHYSICAL if k != "reload"}
    tests["lag"] = ref.sign(2 * transfer["lag"] - den)
    return {
        "tests": tests,
        "D": values(d, den, draws),
        "T": values(t, den, draws),
        "swapped": values(transfer, den, draws),
        "interaction": effects.decompose(
            effect, delta["row1"], delta["rest"], delta["all1"]
        ),
    }


def block(y, draws):
    tab = dict(zip(p.ARMS, y, strict=True))
    doc = {"eligibility": base.eligibility(y), "backgrounds": {}}
    for bg, (lo, hi) in p.PAIRS.items():
        home, goal = tab[lo], tab[hi]
        fwd = {k: tab[f"{k}.{lo}"] for k in p.MODES}
        rev = {k: tab[f"{k}.{hi}"] for k in p.MODES}
        row = {
            "metrics": {},
            "damage": {k: ref.stable(home, fwd[k]) for k in p.PHYSICAL},
            "cuts": {k: ref.compare(home, goal, fwd[k], rev[k]) for k in p.PHYSICAL},
            "endpoints": [base.eligibility([x]) for x in (home, goal)],
        }
        for way, a, b, arms in (
            ("forward", home, goal, fwd),
            ("reverse", goal, home, rev),
        ):
            row[way] = {}
            for name, target in (("natural", b), ("row", arms["m15"])):
                row[way][name] = {
                    "target": ref.compare(a, target, a, target),
                    "routes": {
                        k: ref.compare(a, target, a, arms[k])
                        for k in (*p.FROZEN, *p.FREE)
                    },
                }
        for name, col in (("near", 1), ("far", 2)):

            def score(z, j=col):
                return z[..., 0] - z[..., j]

            a, b = score(home), score(goal)
            x, z = ({k: score(v) for k, v in series.items()} for series in (fwd, rev))
            row["metrics"][name] = {
                "forward": direction(a, b, x, draws),
                "reverse": direction(b, a, z, draws),
                "paired": paired(a, b, x, z, draws),
            }
        doc["backgrounds"][bg] = row
    return doc


def run(root):
    y, audit = v.collect(root)
    draws = base.resample_counts(stats.old.draws(p))
    parts = [block(part, draws) for part in y]
    rows = [row for part in parts for row in part["backgrounds"].values()]
    metrics = [m for row in rows for m in row["metrics"].values()]
    n = sum(
        sum(len(z) for k in ("forward", "reverse") for z in m[k]["tests"].values())
        + len(m["paired"]["tests"])
        for m in metrics
    )
    check(n == 288 and n < p.FAMILY, "test coverage")
    common = {}
    for way in ("forward", "reverse"):
        common[way] = sorted(
            set.intersection(*(set(m[way]["passed"]) for m in metrics))
        )
    both = set(common["forward"]) & set(common["reverse"])
    paired_lag = all(m["paired"]["tests"]["lag"]["pass"] for m in metrics)
    eligible = all(part["eligibility"]["eligible"] for part in parts)
    both_eligible = all(x["eligible"] for row in rows for x in row["endpoints"])
    if not paired_lag:
        both.discard("naturallag")
    specific = [
        k
        for k in ("row1", "rest", "all1")
        if eligible
        and all(row["damage"][k]["intact"] for row in rows)
        and all(m["paired"]["tests"][k]["pass"] for m in metrics)
    ]
    return {
        "spec": p.spec(),
        "tests": n,
        "parts": parts,
        "common": common,
        "eligible": eligible,
        "bothEligible": both_eligible,
        "pairedLag": paired_lag,
        "confirmed": sorted(both) if eligible and both_eligible else [],
        "specific": specific,
        **audit,
    }


if __name__ == "__main__":
    doc = run(p.ROOT)
    stats.write(p.ROOT / "pivot-lagflow.json", doc)
    print(
        doc["common"],
        doc["confirmed"],
        doc["specific"],
        doc["bothEligible"],
        doc["pairedLag"],
    )
