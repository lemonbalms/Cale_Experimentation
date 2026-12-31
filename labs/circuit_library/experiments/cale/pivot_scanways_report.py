"""Separate final-tap and earlier recurrent effects in three layers."""

from math import comb

import numpy as np

from experiments.cale import pivot_relays_report as stats
from experiments.cale import pivot_scanways_verify as v
from experiments.cale.causal_stats import check

p = v.p
base = v.base
TARGETS = {
    "natural": (63, "high"),
    "no34": (60, "high"),
    "pair": (60, 60),
    "triple": (63, 63),
}
ROUTES = tuple(range(64))


def phi(y):
    ans = []
    for j in range(6):
        bit = 1 << j
        ans.append(
            float(
                sum(
                    (y[k | bit] - y[k]) / (6 * comb(5, k.bit_count()))
                    for k in ROUTES
                    if not k & bit
                )
            )
        )
    check(abs(sum(ans) - y[63]) < 1e-8 and y[0] == 0, "additive attribution")
    return ans


def recover(low, goal, paths, mask, counts):
    den = base.stats.count((low - goal) ** 2)
    check(den.sum() > 0, "zero movement")
    delta = {
        k: den - base.stats.count((paths[k] - goal) ** 2)
        for k in ROUTES
        if k & mask == k
    }
    check(not delta[0].any(), "low identity")
    values = stats.values(delta, den, counts)
    tests = {}
    for k, x in delta.items():
        if k in (0, mask):
            continue
        other = delta[k ^ mask]
        tests[str(k)] = {
            name: stats.sign(z)
            for name, z in (
                ("over", 2 * x - den),
                ("under", den - 2 * other),
                ("lead", x - other),
            )
        }
    passed = [
        int(k) for k, items in tests.items() if all(a["pass"] for a in items.values())
    ]
    out = {
        "sse": float(den.sum()),
        "values": {str(k): q for k, q in values.items()},
        "tests": tests,
        "passed": passed,
    }
    if mask == 63:
        out["phi"] = phi([values[k]["value"] for k in ROUTES])
    return out


def choices(low, high, paths):
    ref, baseline = base.stats.outcomes(low, high)
    table = {}
    for k in ROUTES:
        x = paths[k]
        rev, r = base.stats.outcomes(low, x)
        eq = (
            (x[..., 3] == high[..., 3])
            & (x[..., 5] > x[..., 6])
            & (high[..., 5] > high[..., 6])
        )
        r.update(
            shared=int((ref & rev).sum()),
            new=int((~ref & rev).sum()),
            matched=int((ref & rev & eq.all(-1)).sum()),
            same=int(eq.sum()),
            ties=int((x[..., 5] == x[..., 6]).sum()),
            matchable=int((high[..., 5] > high[..., 6]).sum()),
        )
        table[str(k)] = r
    baseline.update(
        home=int(base.stats.wins(low).sum()),
        ties=int((high[..., 5] == high[..., 6]).sum()),
    )
    return {"base": baseline, "paths": table}


def analyze(y, counts):
    eligibility = base.eligibility(y)
    rows = dict(zip(p.ARMS, y, strict=True))
    summary = {}
    for bg, (a, d) in p.PAIRS.items():
        paths = [rows[p.label(bg, k)] for k in ROUTES]
        check(np.array_equal(paths[0], rows[a]), "home")
        metrics = {}
        for name in ("near", "far", "rival"):
            # Frozen rival of the original row remains fixed within each route.
            margins, _ = base.margin(y, name)
            z = dict(zip(p.ARMS, margins, strict=True))
            arms = [z[p.label(bg, k)] for k in ROUTES]
            if name == "rival":
                # A strongest-competitor margin is descriptive, with no sign tests.
                sse = np.square(z[a] - z[d]).sum()
                check(sse > 0, "rival variance")
                metrics[name] = [
                    float(1 - np.square(t - z[d]).sum() / sse) for t in arms
                ]
                continue
            metrics[name] = {}
            for tag, (mask, dest) in TARGETS.items():
                goal = z[d] if dest == "high" else arms[dest]
                metrics[name][tag] = recover(z[a], goal, arms, mask, counts)
        summary[bg] = {"metrics": metrics, "choices": choices(rows[a], rows[d], paths)}
    return {"eligibility": eligibility, "backgrounds": summary}


def run(root):
    jobs, hashes = zip(*(v.validate(root, j) for j in range(3)), strict=True)
    y = v.arrange(jobs)
    counts = base.resample_counts(base.stats.old.draws(p))
    parts = [analyze(a, counts) for a in y]
    taps = np.asarray([r["taps"] for job in jobs for r in job["rows"]]).reshape(
        -1, 3, 2, 3
    )
    eligible = all(r["eligibility"]["eligible"] for r in parts)
    metrics = [
        r["metrics"][gap]
        for part in parts
        for r in part["backgrounds"].values()
        for gap in ("near", "far")
    ]
    n = sum(len(o["tests"]) * 3 for m in metrics for o in m.values())
    check(n == 3648 and n < p.FAMILY, "hypothesis count")
    common = {
        tag: sorted(set.intersection(*(set(m[tag]["passed"]) for m in metrics)))
        if eligible
        else []
        for tag in TARGETS
    }
    return {
        "spec": p.spec(),
        "sources": list(hashes),
        "taps": taps.sum(0).tolist(),
        "filters": v.FILTERS,
        "tests": n,
        "parts": parts,
        "common": common,
        "eligible": eligible,
    }


if __name__ == "__main__":
    d = run(p.ROOT)
    base.stats.write(p.ROOT / "pivot-scanways.json", d)
    print(d["eligible"], d["common"])
