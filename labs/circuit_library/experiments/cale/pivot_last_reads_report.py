"""Conditional prefix readouts, restored weight banks and reciprocal choices."""

import numpy as np

from experiments.cale import pivot_last_reads_verify as verify
from experiments.cale import pivot_sluice_report as prior
from experiments.cale.causal_stats import check

p, base = verify.p, verify.base
stats = base.stats
METRICS = ("near", "far", "rival")
BASIS = ("native", *p.ORIGINS, *p.CROSS, *p.SUMS, *p.PARAM)
MATES = {
    k: next(z for z, t in p.ROUTES.items() if tuple(j ^ 63 for j in pair) == t)
    for k, pair in p.ROUTES.items()
}


def tests(values, weights, err):
    h, t, l, s, st, u = (values[k] for k in ("H", "T", "joint", "second", "ST", "Ju"))
    a, c, r, q = (weights[k] for k in p.WEIGHTS)
    out = {
        "T": {
            "positive": h,
            "half": 2 * t - h,
            "key": t - values["K"],
            "value": t - values["V"],
        },
        "ST": {
            "positive": l,
            "half": 2 * st - l,
            "second": st - s,
            "tip": st - t,
            "stop": l - 2 * u,
            "larger": st - u,
        },
        "bank": {"positive": l, "half": l - 2 * a, "other": c - a},
        "rescue": {
            "deficit": l - a,
            "half": 2 * r - a - l,
            "other": r - q,
            "bankError": err["bank0"] - err["rescue7"],
            "otherError": err["rescue6"] - err["rescue7"],
        },
    }
    w = err["native"]
    for k in ("sumJ", "sumH"):
        lo, hi = p.SUMS[k]
        x, y, z = err[lo], err[hi], err[k]
        out[k] = {
            "lo": x - z,
            "hi": y - z,
            "tenth": w - 10 * z,
            "logit": err[k + "Logit"] - z,
            "loUseful": w - x,
            "hiUseful": w - y,
            "loIncomplete": x,
            "hiIncomplete": y,
        }
    return out


def route(tab, bg, counts, eligible, primary):
    lo, hi = p.PAIRS[bg]
    low, high = tab[lo], tab[hi]
    den = stats.count((low - high) ** 2)
    check(den.sum() > 0, "nonzero conditional movement")
    energy = {k: den - stats.count((tab[bg + "." + k] - high) ** 2) for k in p.ROUTES}
    check(
        np.array_equal(energy["m63"], den) and not energy["m0"].any(), "both endpoints"
    )
    out = {
        "power": float(den.sum()),
        "values": {k: stats.ratio(v, den, counts) for k, v in energy.items()},
    }
    if primary:
        contrasts = {}
        for k, v in energy.items():
            if k not in ("m0", "m63"):
                reverse = energy[MATES[k]]
                contrasts[k] = {
                    "half": 2 * v - den,
                    "closed": den - 2 * reverse,
                    "greater": v - reverse,
                }
        out.update(prior.prior.assess(contrasts, eligible))
    return out


def measure(y, m, counts, eligible):
    score, want = base.margin(y, m)
    tab = dict(zip(p.ARMS, score, strict=True))
    n, l = tab["native"], tab["joint"]
    den = stats.count((want - n) ** 2)
    err = {
        k: stats.count((tab[k] - l) ** 2)
        for k in ("native", "H", "T", "Ju", "Jh", "sumH", "sumJ")
    }
    power = err["native"]
    check(den.sum() > 0 and power.sum() > 0, "positive power")
    for k in ("sumJ", "sumH"):
        a, b = p.SUMS[k]
        err[k + "Logit"] = stats.count((tab[a] + tab[b] - n - l) ** 2)
    values = {k: den - stats.count((tab[k] - want) ** 2) for k in BASIS}
    weights = {}
    for k in p.WEIGHTS:
        u = tab[k + "J"] - tab[k + "N"]
        weights[k] = den - stats.count((u - (want - n)) ** 2)
        err[k] = stats.count((u - (l - n)) ** 2)
    primary = m != "rival"
    out = {
        "values": {
            k: {**stats.ratio(v, den, counts), "mean": float(tab[k].mean())}
            for k, v in values.items()
        },
        "weights": {k: stats.ratio(v, den, counts) for k, v in weights.items()},
        "errors": {k: stats.ratio(v, power, counts) for k, v in err.items()},
        "sumST": stats.ratio(
            stats.count((tab["sumST"] - tab["ST"]) ** 2),
            stats.count((tab["ST"] - n) ** 2),
            counts,
        ),
        "paths": {bg: route(tab, bg, counts, eligible, primary) for bg in p.PAIRS},
    }
    if primary:
        out.update(prior.prior.assess(tests(values, weights, err), eligible))
    return out


def decisions(tab, lo, hi, arms):
    n, d = tab[lo], tab[hi]
    flipped, reference = stats.outcomes(n, d)
    result = {}
    for key in arms:
        t = tab[key]
        reverse, counts = stats.outcomes(n, t)
        equal = (
            (t[..., 3] == d[..., 3]) & (t[..., 5] > t[..., 6]) & (d[..., 5] > d[..., 6])
        )
        both = flipped & equal.all(-1)
        counts.update(
            shared=int((flipped & reverse).sum()),
            new=int((~flipped & reverse).sum()),
            matched=int(both.sum()),
            same=int(equal.sum()),
            matchedBlocks=stats.count(both).reshape(2, 96).sum(1).tolist(),
            stems=int((stats.count(reverse) > 0).sum()),
            reproduced=bool(
                all(reference["byBlock"])
                and both.sum() == flipped.sum()
                and not (reverse & ~flipped).any()
            ),
        )
        result[key] = counts
    return result


def cases(tab):
    subsets = {}
    for name, (a, b) in {**p.PAIRS, "j": ("native", "joint")}.items():
        rev, _ = stats.outcomes(tab[a], tab[b])
        for idx in np.argwhere(rev).tolist():
            subsets.setdefault(tuple(idx), []).append(name)
    rows = []
    for coord, which in sorted(subsets.items()):
        stem, panel, cue, place = coord
        words = p.Panel(0).words(12 * (stem // 96) + 8 * panel + cue)
        word = words[stem % 96][place]
        t = np.asarray([v[coord] for v in tab.values()])
        rows.append(
            {
                "indices": list(coord),
                "letters": word,
                "target": word[5 * cue],
                "which": which,
                "winners": t[..., 3].astype(int).tolist(),
                "ties": (t[..., 5] == t[..., 6]).tolist(),
                "wins": stats.wins(t).tolist(),
                "lead": (
                    t[..., 0] - np.where(t[..., 0] == t[..., 5], t[..., 6], t[..., 5])
                ).tolist(),
            }
        )
    return rows


def common(groups):
    return sorted(set.intersection(*(set(g["passed"]) for g in groups)))


def analyze(contexts):
    scores = [c[m] for c in contexts for m in METRICS[:2]]
    paths = {bg: [s["paths"][bg] for s in scores] for bg in p.PAIRS}
    groups = paths["n"] + paths["f"]
    both = common(groups)
    selected = [i for i in range(1, 63) if f"m{i}" in both]
    minimal = [
        i for i in selected if not any(j != i and (i & j) == j for j in selected)
    ]
    mandatory = [
        i for i in p.LEVELS if selected and all(m & (1 << (i - 34)) for m in selected)
    ]
    preserved = {}
    for bg in (*p.PAIRS, "j"):
        sets = [
            {
                k
                for k, r in c["decisions"][bg].items()
                if r["reproduced"] and c["eligible"]
            }
            for c in contexts
        ]
        preserved[bg] = sorted(set.intersection(*sets))
    n = sum(len(t) for row in scores + groups for t in row["tests"].values())
    check(n == 2152 and n < p.FAMILY and p.FAMILY == stats.p.FAMILY, "multiplicity")
    return {
        "eligible": all(c["eligible"] for c in contexts),
        "paths": {bg: common(t) for bg, t in paths.items()},
        "both": both,
        "minimal": minimal,
        "mandatory": mandatory,
        "other": common(scores),
        "preserved": preserved,
        "tests": n,
    }


def summarize(jobs):
    y = verify.arrange(jobs)
    counts = base.resample_counts(stats.old.draws(p))
    contexts = []
    for block in y:
        c = base.eligibility(block)
        tab = dict(zip(p.ARMS, block, strict=True))
        c["decisions"] = {"j": decisions(tab, "native", "joint", p.ARMS)}
        for bg, (lo, hi) in p.PAIRS.items():
            c["decisions"][bg] = decisions(
                tab, lo, hi, (*BASIS, *(bg + "." + k for k in p.ROUTES))
            )
        c["cases"] = cases(tab)
        for m in METRICS:
            c[m] = measure(block, m, counts, c["eligible"])
        contexts.append(c)
    return {"results": analyze(contexts), "arms": list(p.ARMS), "contexts": contexts}


def run(root):
    jobs, hashes = zip(*(verify.validate(root, j) for j in range(3)), strict=True)
    check(
        all(
            all(
                t[k] == jobs[0][k]
                for k in ("weights", "projection", "factors", "source")
            )
            for t in jobs
        ),
        "same model",
    )
    return {
        "spec": p.spec(),
        "tokens": verify.TOKENS,
        "sources": list(hashes),
        **summarize(jobs),
    }


if __name__ == "__main__":
    doc = run(p.ROOT)
    stats.write(p.ROOT / "pivot-last-reads.json", doc)
    r = doc["results"]
    print({k: r[k] for k in ("eligible", "tests", "minimal", "mandatory", "other")})
    for c in doc["contexts"]:
        print(c["eligible"], c["bad"], len(c["cases"]))
