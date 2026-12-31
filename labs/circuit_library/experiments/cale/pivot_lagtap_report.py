"""Distinguish the filter's direct effect from end-to-end necessity."""

import numpy as np

from experiments.cale import pivot_lagtap_verify as v
from experiments.cale import pivot_scanwrites_report as w
from experiments.cale.causal_stats import check

p, base, stats = v.p, w.base, w.base.stats


def sign(x):
    t = stats.sign(x)
    t["pass"] = min(t["means"]) > 0 and t["p"] < 0.025 / p.FAMILY
    return t


def geometry(h, arms):
    results = {}
    for k in (1, 2):
        a, b, z = (arms[m] - h for m in (k, k * 16, k * 17))
        norm = np.linalg.norm
        results[str(k)] = {
            "cosine": float((a * b).sum() / (norm(a) * norm(b))),
            "residual": float(norm(z - a - b) / norm(z)),
        }
    return results


def measures(home, goal, cuts, hist, draws):
    effect = goal - home
    den = stats.count(effect**2)
    parts = {k: b - a for k, (a, b) in cuts.items()}
    drop = {k: den - stats.count(z**2) for k, z in parts.items()}
    keep = {k: den - stats.count((z - effect) ** 2) for k, z in parts.items()}
    check(
        (drop["reload"] == 0).all() and (keep["reload"] == den).all(),
        "complete recovery",
    )
    tests = {}
    for prefix in ("row", "all"):
        d = drop[prefix + "1"]
        tests[prefix + "Over"] = sign(2 * d - den)
        for lag in (0, 2, 3):
            tests[prefix + str(lag)] = sign(d - drop[prefix + str(lag)])
    for a, b in (("row1", "rest"), ("L38", "L36"), ("key", "value")):
        tests[a + "Lead"] = sign(drop[a] - drop[b])
        tests[b + "Lead"] = sign(drop[b] - drop[a])
    tests["rescueOver"] = sign(2 * keep["rest"] - den)
    tests["rescueLead"] = sign(keep["rest"] - keep["all1"])
    tests["turn"] = sign(den - keep["turn"])
    # Estimate each intervention on matched low and high, never against a common low.
    scores = {"D": w.r.values(drop, den, draws), "T": w.r.values(keep, den, draws)}
    for label, target in (("natural", goal), ("history", hist[63])):
        depart = stats.count((target - home) ** 2)
        rec = {str(k): depart - stats.count((a - target) ** 2) for k, a in hist.items()}
        scores[label] = w.r.values(rec, depart, draws)
        for m in (51, 12, 48, 15):
            a, b = rec[str(m)], rec[str(63 ^ m)]
            prefix = label + str(m)
            tests[prefix + "Over"] = sign(2 * a - depart)
            tests[prefix + "Under"] = sign(depart - 2 * b)
            tests[prefix + "Lead"] = sign(a - b)
        tests[label + "Rotate"] = sign(rec["51"] - rec["-51"])
    passed = {k for k, v in tests.items() if v["pass"]}
    verdict = []
    for k in ("row", "all"):
        if all(k + suffix in passed for suffix in ("Over", "0", "2", "3")):
            verdict.append(k)
    if {"rescueOver", "rescueLead"} <= passed:
        verdict.append("rescue")
    for label in ("natural", "history"):
        for m in (51, 12, 48, 15):
            key = label + str(m)
            if all(key + s in passed for s in ("Over", "Under", "Lead")) and (
                m != 51 or label + "Rotate" in passed
            ):
                verdict.append(key)
    return {
        "sse": float(den.sum()),
        "scores": scores,
        "tests": tests,
        "passed": sorted(passed),
        "verdict": verdict,
        "geometry": geometry(home, hist),
    }


def stable(home, edited):
    basecheck = base.eligibility([home])
    alt = base.eligibility([edited])
    lost = stats.wins(home) & ~stats.wins(edited)
    maximum = int(lost.reshape(2, 96, -1).sum(1).max())
    return {
        "original": basecheck,
        "cut": alt,
        "lostMax": maximum,
        "lost": int(lost.sum()),
        "gained": int((~stats.wins(home) & stats.wins(edited)).sum()),
        "intact": basecheck["eligible"] and alt["eligible"] and maximum <= 1,
    }


def compare(home, goal, a, b):
    def transitions(x, y):
        left, right = (w.rank(z)[0] for z in (x, y))
        flip, doc = stats.outcomes(x, y)
        return left, right, (left != right) & (left >= 0) & (right >= 0), flip, doc

    x, y, moved, rev, _ = transitions(home, goal)
    before, after, now, turned, doc = transitions(a, b)
    matched = (x == before) & (y == after)
    doc.update(
        moves=int(now.sum()),
        matched=int((moved & matched).sum()),
        added=int((now & ~moved).sum()),
        lostLow=int((stats.wins(home) & ~stats.wins(a)).sum()),
        gainedLow=int((~stats.wins(home) & stats.wins(a)).sum()),
        tiesLow=int((before < 0).sum()),
        bothMatch=int((turned & rev & matched.all(-1)).sum()),
        new=int((turned & ~rev).sum()),
        exactMoves=bool(
            moved.any() and (matched | ~moved).all() and np.array_equal(moved, now)
        ),
    )
    return doc


def block(y, draws):
    table = dict(zip(p.ARMS, y, strict=True))
    result = {"eligibility": base.eligibility(y), "backgrounds": {}}
    for bg, (lo, hi) in p.PAIRS.items():
        home, goal = table[lo], table[hi]
        cuts = {k: (table[k + "." + lo], table[k + "." + hi]) for k in p.CUTS}
        hist = {m: table[f"{bg}.{m}"] for m in p.HISTORY}
        row = {
            "damage": {k: stable(home, a) for k, (a, _) in cuts.items()},
            "metrics": {},
            "goal": compare(home, goal, home, goal),
            "cuts": {k: compare(home, goal, a, b) for k, (a, b) in cuts.items()},
            "routes": {
                key: {str(m): compare(home, z, home, arm) for m, arm in hist.items()}
                for key, z in (("natural", goal), ("history", hist[63]))
            },
        }
        for name, col in (("near", 1), ("far", 2)):

            def score(z, j=col):
                return z[..., 0] - z[..., j]

            row["metrics"][name] = measures(
                score(home),
                score(goal),
                {k: (score(a), score(b)) for k, (a, b) in cuts.items()},
                {k: score(z) for k, z in hist.items()},
                draws,
            )
        result["backgrounds"][bg] = row
    return result


def run(root):
    y, audit = v.collect(root)
    draws = base.resample_counts(stats.old.draws(p))
    parts = [block(z, draws) for z in y]
    rows = [a for doc in parts for a in doc["backgrounds"].values()]
    metrics = [m for row in rows for m in row["metrics"].values()]
    n = sum(len(m["tests"]) for m in metrics)
    check(n == 344 and len(rows) == 4, "test family")
    ok = all(doc["eligibility"]["eligible"] for doc in parts)
    common = {
        key: sorted(set.intersection(*(set(m[key]) for m in metrics))) if ok else []
        for key in ("passed", "verdict")
    }
    intact = [k for k in p.CUTS if all(r["damage"][k]["intact"] for r in rows)]
    specific = [
        k for k in ("row", "all") if k in common["verdict"] and k + "1" in intact
    ]
    return {
        "spec": p.spec(),
        "tests": n,
        "eligible": ok,
        "common": common,
        "intact": intact,
        "specific": specific,
        "parts": parts,
        **audit,
    }


if __name__ == "__main__":
    d = run(p.ROOT)
    stats.write(p.ROOT / "pivot-lagtap.json", d)
    print(d["eligible"], d["intact"], d["common"], d["specific"])
