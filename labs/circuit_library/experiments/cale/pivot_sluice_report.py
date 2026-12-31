"""Predeclared head, operand, dose and reconstruction tests on held-out inputs."""

import numpy as np

from experiments.cale import pivot_funnel_report as prior
from experiments.cale import pivot_sluice_verify as verify
from experiments.cale.causal_stats import check

p, base = verify.p, verify.base
stats = base.stats


def tests_for_cube(energy):
    # Success on A and failure on its complement are distinct interventions.
    t = energy["mix31"]
    groups = {}
    for i in range(1, 31):
        u = energy[p.CUBE[i]]
        b = energy[p.CUBE[31 ^ i]]
        groups[p.CUBE[i]] = {
            "positive": t,
            "only": 2 * u - t,
            "stop": t - 2 * b,
            "greater": u - b,
        }
    return groups


def score_tests(e, err, cut, loss):
    t, l, b = e["tip"], e["joint"], e["bank"]
    groups = tests_for_cube(e)
    groups["site"] = {
        "positive": b,
        "half": 2 * t - b,
        **{k: t - e[k] for k in ("h6", "h15", "p59", "p62")},
    }
    groups["dominant"] = {"positive": l, "send": 2 * t - l, "stop": l - 2 * e["tipOff"]}
    for i in p.CUTS:
        groups[f"stop{i}"] = {"positive": l, "half": l - 2 * e[f"stop{i}"]}
    u = err["native"]
    for k in p.MASKS:
        a, d, z = err[k], err[k + "Off"], err[k + "Sum"]
        groups[k + "Sum"] = {
            "only": a - z,
            "off": d - z,
            "tenth": u - 10 * z,
            "logit": err[k + "Logit"] - z,
            "onlyUseful": u - a,
            "offUseful": u - d,
            "onlyIncomplete": a,
            "offIncomplete": d,
        }
    for kind in "QG":
        ab = cut[kind + "7"]
        lead = loss[kind + "7"]
        groups[kind + "transfer"] = {
            "positive": l,
            "half": l - 2 * ab,
            "six": cut[kind + "6"] - ab,
            "fifteen": cut[kind + "15"] - ab,
        }
        groups[kind + "lead"] = {
            "positive": lead,
            "six": lead - loss[kind + "6"],
            "fifteen": lead - loss[kind + "15"],
        }
    return groups


def cross(e, den):
    result = []
    keys = ("tip", *p.CROSS)
    for block in (slice(96), slice(96, None)):
        vals = {k: float(e[k][block].sum() / den[block].sum()) for k in keys}
        half = vals["tip"] / 2
        valid = (
            half > 0
            and vals["rest"] < half
            and min(vals["axis"], vals["mean"])
            > max(half, vals["roll"], vals["reverse"])
        )
        result.append({"values": vals, "pass": valid})
    return result


def geometry(errors, meta, counts, eligible):
    den = stats.count(errors[0])
    num = {k: den - stats.count(errors[i]) for i, k in enumerate(p.CUBE)}
    changed = errors[0] > 0
    check(den.sum() > 0, "no head displacement")
    result = prior.assess(tests_for_cube(num), eligible)
    result["values"] = {k: stats.ratio(v, den, counts) for k, v in num.items()}
    result["changed"] = int(changed.sum())
    result["observations"] = changed.size
    result["cosine"] = float(meta[0][changed].mean())
    result["fraction"] = float(meta[1].sum() / den.sum())
    result["blocks"] = [
        {
            "changed": int(changed[a].sum()),
            "cosine": float(meta[0, a][changed[a]].mean())
            if changed[a].any()
            else None,
            "fraction": float(meta[1, a].sum() / den[a].sum())
            if den[a].sum() > 0
            else None,
        }
        for a in (slice(96), slice(96, None))
    ]
    return result


def magnitude(y, metric, counts, eligible):
    scores, want = base.margin(y, metric)
    tab = dict(zip(p.ARMS, scores, strict=True))
    n, l = tab["native"], tab["joint"]
    d = want - n
    den = stats.count(d**2)
    power = stats.count((l - n) ** 2)
    check(den.sum() > 0 and power.sum() > 0, "nonzero changes")
    e = {k: den - stats.count((v - want) ** 2) for k, v in tab.items()}
    err = {
        k: stats.count((v - l) ** 2)
        for k, v in tab.items()
        if k == "native" or k.endswith(("Off", "Sum")) or k in p.MASKS
    }
    for k in p.MASKS:
        err[k + "Logit"] = stats.count((tab[k] + tab[k + "Off"] - n - l) ** 2)
    cut = {
        k: den - stats.count((tab[k + "J"] - tab[k + "N"] - d) ** 2) for k in p.WEIGHTS
    }
    loss = {k: stats.count(n - tab[k + "N"]) for k in p.WEIGHTS}
    vals = {}
    for k, v in tab.items():
        score = (
            stats.ratio(e[k], den, counts)
            if k not in p.CROSS
            else {"value": float(e[k].sum() / den.sum())}
        )
        vals[k] = {
            **score,
            "mean": float(v.mean()),
            "lost": int(((n > 0) & (v <= 0)).sum()),
            "gained": int(((n <= 0) & (v > 0)).sum()),
        }
    out = {
        "values": vals,
        "errors": {k: stats.ratio(v, power, counts) for k, v in err.items()},
        "weights": {
            k: {**stats.ratio(v, den, counts), "loss": float(loss[k].sum() / n.size)}
            for k, v in cut.items()
        },
        "cross": cross(e, den),
    }
    if metric != "rival":
        out.update(prior.assess(score_tests(e, err, cut, loss), eligible))
    return out


def choices(y):
    scores = dict(zip(p.ARMS, y, strict=True))
    n, l = scores["native"], scores["joint"]
    result = {}
    joint, source = stats.outcomes(n, l)
    both = all(source["byBlock"])
    for k, v in scores.items():
        flip, row = stats.outcomes(n, v)
        equal = (
            (v[..., 3] == l[..., 3]) & (v[..., 5] > v[..., 6]) & (l[..., 5] > l[..., 6])
        )
        matched = joint & equal.all(-1)
        row.update(
            shared=int((flip & joint).sum()),
            new=int((flip & ~joint).sum()),
            same=int(equal.sum()),
            bothSame=int(matched.sum()),
            bothBlocks=stats.count(matched).reshape(2, 96).sum(1).tolist(),
        )
        result[k] = row
    examples = []
    for stem, panel, cue, place in np.argwhere(joint).tolist():
        word = p.Panel(0).words(12 * (stem // 96) + 8 * panel + cue)[stem % 96][place]
        a = y[:, stem, panel, cue, place]
        # Preserve both genuine winners, including ties and third-token outcomes.
        examples.append(
            {
                "indices": [stem, panel, cue, place],
                "letters": word,
                "target": word[5 * cue],
                "winners": a[..., 3].astype(int).tolist(),
                "ties": (a[..., 5] == a[..., 6]).tolist(),
                "wins": stats.wins(a).tolist(),
                "leads": (
                    a[..., 0] - np.where(a[..., 0] == a[..., 5], a[..., 6], a[..., 5])
                ).tolist(),
            }
        )
    return {
        "decisions": result,
        "cases": examples,
        "replication": bool(both and len(examples) == result["fullSum"]["bothSame"]),
    }


def agreement(groups):
    metrics = [t[m] for t in groups for m in ("near", "far")]
    local = [t["geometry"] for t in groups]

    def common(parts):
        return set.intersection(*(set(x["passed"]) for x in parts))

    paths = common(metrics) & common(local)
    minimal = [
        i
        for i in range(1, 31)
        if p.CUBE[i] in paths
        and not any(
            j != i and (i & j) == j and p.CUBE[j] in paths for j in range(1, 31)
        )
    ]
    return {
        "score": sorted(common(metrics)),
        "geometry": sorted(common(local)),
        "both": sorted(paths),
        "minimal": minimal,
        "cross": all(
            t["eligible"] and all(b["pass"] for b in t[m]["cross"])
            for t in groups
            for m in ("near", "far")
        ),
        "replication": all(t["eligible"] and t["replication"] for t in groups),
        "tests": sum(len(v) for z in metrics + local for v in z["tests"].values()),
    }


def summarize(jobs):
    y, errors, meta = verify.arrange(jobs)
    counts = base.resample_counts(stats.old.draws(p))
    groups = []
    for j, t in enumerate(y):
        g = base.eligibility(t)
        g.update(choices(t))
        g["geometry"] = geometry(errors[j], meta[j], counts, g["eligible"])
        for m in ("near", "far", "rival"):
            g[m] = magnitude(t, m, counts, g["eligible"])
        groups.append(g)
    results = agreement(groups)
    check(results["tests"] < p.FAMILY and p.FAMILY == stats.p.FAMILY, "family")
    return {"contexts": groups, "results": results, "arms": list(p.ARMS)}


def run(root):
    jobs, hashes = zip(*(verify.validate(root, j) for j in range(3)), strict=True)
    check(
        all(
            t["weights"] == jobs[0]["weights"] and t["factors"] == jobs[0]["factors"]
            for t in jobs
        ),
        "same checkpoint",
    )
    return {
        "spec": p.spec(),
        "sources": list(hashes),
        "tokens": verify.TOKENS,
        **summarize(jobs),
    }


if __name__ == "__main__":
    doc = run(p.ROOT)
    stats.write(p.ROOT / "pivot-sluice.json", doc)
    print(doc["results"])
    for g in doc["contexts"]:
        print(g["eligible"], g["bad"], len(g["cases"]), g["geometry"]["changed"])
