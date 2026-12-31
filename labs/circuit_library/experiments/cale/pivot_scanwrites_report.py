"""Which state updates transmit a fixed position's influence to the last read?"""

from math import comb

import numpy as np

from experiments.cale import pivot_relays_report as r
from experiments.cale import pivot_scanwrites_verify as v
from experiments.cale.causal_stats import check

base, p = v.base, v.p
NONE = (0, 0)
ALL = (63, 63)


def label(route):
    return ".".join(map(str, route))


def phi(scores, grid):
    y = np.array([scores[label(k)]["value"] for k in grid])
    out = []
    for bit in (1, 2, 4, 8):
        out.append(
            float(
                sum(
                    (y[k | bit] - y[k]) / (4 * comb(3, k.bit_count()))
                    for k in range(16)
                    if not k & bit
                )
            )
        )
    check(abs(sum(out) - y[-1]) < 1e-9 and y[0] == 0, "order average")
    return out


def measure(home, target, paths, counts):
    den = base.stats.count((home - target) ** 2)
    red = {k: den - base.stats.count((z - target) ** 2) for k, z in paths.items()}
    check(not red[NONE].any() and den.sum() > 0, "endpoint")
    scores = r.values({label(k): x for k, x in red.items()}, den, counts)
    tests = {}
    for k in p.EXACT:
        if k in (NONE, ALL):
            continue
        a = red[k]
        b = red[(63 ^ k[0], 63 ^ k[1])]
        tests[label(k)] = {
            "over": r.sign(2 * a - den),
            "under": r.sign(den - 2 * b),
            "lead": r.sign(a - b),
        }
    control = {str(k): r.sign(red[k, k] - red[-k, -k]) for k in p.ROTATED}
    passed = [k for k, t in tests.items() if all(c["pass"] for c in t.values())]
    return {
        "sse": float(den.sum()),
        "scores": scores,
        "tests": tests,
        "passed": passed,
        "phi": {kind: phi(scores, grid) for kind, grid in p.GRID.items()},
        "control": control,
        "beats": [k for k, t in control.items() if t["pass"]],
    }


def rank(a):
    ids = r.prior.identity(a)
    return ids, base.stats.wins(a)


def choices(home, target, paths):
    first, ok = rank(home)
    goal, want = rank(target)
    rev, summary = base.stats.outcomes(home, target)
    moves = (first != goal) & (first >= 0) & (goal >= 0)
    summary.update(
        home=int(ok.sum()), moves=int(moves.sum()), matchable=int((goal >= 0).sum())
    )
    table = {}
    for k, z in paths.items():
        now, won = rank(z)
        hit = (goal >= 0) & (goal == now)
        flip, out = base.stats.outcomes(home, z)
        changed = (first >= 0) & (now >= 0) & (first != now)
        out.update(
            matched=int((moves & hit).sum()),
            added=int((~moves & changed).sum()),
            recovered=int((~ok & want & won).sum()),
            lostTogether=int((ok & ~want & ~won).sum()),
            shared=int((flip & rev).sum()),
            bothMatch=int((rev & flip & hit.all(-1)).sum()),
            new=int((flip & ~rev).sum()),
            same=int(hit.sum()),
        )
        table[label(k)] = out
    return {"goal": summary, "paths": table}


def analyze(y, draws):
    rows = dict(zip(p.ARMS, y, strict=True))
    out = {"eligibility": base.eligibility(y), "backgrounds": {}}
    for bg, (a, b) in p.PAIRS.items():
        lo = rows[a]
        paths = {k: rows[p.label(bg, k)] for k in p.ROUTES}
        check(np.array_equal(paths[NONE], lo), "origin")
        target = {}
        for name, high in (("natural", rows[b]), ("history", paths[ALL])):
            metrics = {}
            for metric, col in (("near", 1), ("far", 2)):

                def margin(z, j=col):
                    return z[..., 0] - z[..., j]

                metrics[metric] = measure(
                    margin(lo),
                    margin(high),
                    {k: margin(z) for k, z in paths.items()},
                    draws,
                )
            target[name] = {"metrics": metrics, "choices": choices(lo, high, paths)}
        out["backgrounds"][bg] = target
    return out


def run(root):
    jobs, hashes = zip(*(v.validate(root, j) for j in range(3)), strict=True)
    y = v.arrange(jobs)
    draws = base.resample_counts(base.stats.old.draws(p))
    parts = [analyze(z, draws) for z in y]
    ok = all(t["eligibility"]["eligible"] for t in parts)
    energy = np.asarray([row["norms"] for job in jobs for row in job["rows"]])
    ratio = np.sqrt(energy[..., 1] / energy[..., 0])
    tests = 0
    common = {}
    for tag in ("natural", "history"):
        metrics = [
            g
            for t in parts
            for bg in t["backgrounds"].values()
            for g in bg[tag]["metrics"].values()
        ]
        tests += sum(3 * len(g["tests"]) + len(g["control"]) for g in metrics)
        common[tag] = {
            name: sorted(set.intersection(*(set(g[name]) for g in metrics)))
            if ok
            else []
            for name in ("passed", "beats")
        }
    check(tests == 1968 and tests < p.FAMILY, "family")
    return {
        "spec": p.spec(),
        "sources": hashes,
        "tests": tests,
        "eligible": ok,
        "common": common,
        "normRange": [float(ratio.min()), float(ratio.max())],
        "parts": parts,
    }


if __name__ == "__main__":
    doc = run(p.ROOT)
    base.stats.write(p.ROOT / "pivot-scanwrites.json", doc)
    print(doc["eligible"], doc["common"])
