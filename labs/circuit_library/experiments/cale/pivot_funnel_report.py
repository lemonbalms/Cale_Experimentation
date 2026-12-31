"""Position, raw-write and matched recombination contrasts registered in 720."""

import numpy as np

from experiments.cale import pivot_funnel as p
from experiments.cale import pivot_funnel_verify as verify
from experiments.cale.causal_stats import check

old = verify.old
stats = old.stats
CUTS = tuple(f"{i}{w}" for i in p.LEVELS for w in p.WRITES)
TRACK = ("sum35", "sum36", "sum37", "38Mid", "sum38", "39Mid", "sum39", "sumMix")
STAGES = (*TRACK, "37Mid", *(k + "Sum" for k in CUTS))


def hypotheses(e, errors):
    groups = {}

    def register(k, **parts):
        groups[k] = parts

    r, l, v = e["rest"], e["source"], e["p123"]
    for loc in p.SETS:
        complement = "".join(x for x in "123" if x not in loc)
        x = e["p" + loc]
        register(
            "p" + loc,
            positive=r,
            half=2 * x - r,
            complement=x - (e["p" + complement] if complement else 0),
            control=x - e["c" + loc],
        )
        if loc == "123":
            groups["p123"]["leaveOut"] = r - 2 * e["residue"]
        if len(loc) != 2:
            for h, other, ctrl in (("a", "b", "u"), ("b", "a", "v")):
                y = e[h + loc]
                register(
                    h + loc,
                    positive=r,
                    half=2 * y - r,
                    other=y - e[other + loc],
                    control=y - e[ctrl + loc],
                )
    register("closure", positive=l, half=2 * v - l, stop=l - 2 * e["pOff"])
    for k in CUTS:
        a, b = e[k + "Only"], e[k + "Stop"]
        register(k, positive=l, only=2 * a - l, stop=l - 2 * b, more=a - b)
    compare = {}
    for k in CUTS:
        if k != "38Att":
            compare["over" + k] = e["38AttOnly"] - e[k + "Only"]
            compare["under" + k] = e[k + "Stop"] - e["38AttStop"]
    register("selective", **groups["38Att"], **compare)
    register(
        "serial",
        **groups["closure"],
        send=2 * e["pairOnly"] - v,
        interrupt=v - 2 * e["pairStop"],
        above=e["pairOnly"] - e["pairStop"],
    )
    for lo, hi in ((37, 38), (38, 39)):
        diff = errors[f"sum{hi}"] - errors[f"sum{lo}"]
        register(f"more{hi}", delta=diff)
        register(f"less{hi}", delta=-diff)
    return groups


def assess(groups, eligible):
    tests = {
        k: {j: stats.sign(x) for j, x in parts.items()} for k, parts in groups.items()
    }
    failed = {
        k: [j for j, v in sub.items() if not v["pass"]] for k, sub in tests.items()
    }
    return {
        "tests": tests,
        "failed": failed,
        "passed": [k for k, v in failed.items() if eligible and not v],
    }


def magnitude(y, m, counts, eligible):
    scores, desired = old.margin(y, m)
    by_arm = dict(zip(p.ARMS, scores, strict=True))
    n = scores[0]
    den = stats.count((desired - n) ** 2)
    track = {}
    for s in p.SITES:
        a = {k: by_arm[s + "." + k] for k in p.arms_at(39) + ("sumMix",)}
        l = a["source"]
        e = {k: den - stats.count((desired - v) ** 2) for k, v in a.items()}
        values = {}
        for k, v in a.items():
            values[k] = {
                **stats.ratio(e[k], den, counts),
                "mean": float(v.mean()),
                "lost": int(((n > 0) & (v <= 0)).sum()),
                "gained": int(((n <= 0) & (v > 0)).sum()),
            }
        # The second denominator measures divergence from L, never from the opposite wording.
        power = stats.count((l - n) ** 2)
        errs = {k: stats.count((a[k] - l) ** 2) for k in STAGES}
        errs["arithmetic"] = stats.count((a["all"] + a["allOff"] - n - l) ** 2)
        raw = {
            "values": values,
            "errors": {k: stats.ratio(x, power, counts) for k, x in errs.items()},
        }
        if m != "rival":
            raw.update(assess(hypotheses(e, errs), eligible))
        track[s] = raw
    return {"mean": float(n.mean()), "bySource": track}


def decisions(y):
    flips = {}
    data = {}
    for k, arm in zip(p.ARMS, y, strict=True):
        flips[k], data[k] = stats.outcomes(y[0], arm)
    return flips, data


def overlap(flips, rows, s, eligible):
    def hit(k):
        return flips[s + "." + k]

    joint = hit("source")
    for k in p.arms_at(39) + ("sumMix",):
        rows[s + "." + k]["shared"] = int((joint & hit(k)).sum())
    for k in CUTS + ("pair",):
        z = joint & hit(k + "Only") & ~hit(k + "Stop")
        arm = rows[s + "." + k + "Only"]
        arm.update(
            mediated=int(z.sum()), blocks=stats.count(z).reshape(2, 96).sum(1).tolist()
        )
    v = {k: stats.count(joint & hit(k + "Only") & ~hit(k + "Stop")) for k in CUTS}
    totals = stats.count(joint)
    both = bool((totals.reshape(2, 96).sum(1) > 0).all())
    pattern = (
        both
        and not (joint & hit("38AttStop")).any()
        and not (joint & ~hit("38MlpStop")).any()
    )
    group = {"majority": 2 * v["38Att"] - totals}
    for k in CUTS:
        if k != "38Att":
            group["over" + k] = v["38Att"] - v[k]
    return {
        "bothBlocks": both,
        "pattern": bool(eligible and pattern),
        **assess({"38Att": group}, eligible and both),
    }


def case_data(y, names, s, st, indices, letters, cue):
    n, l, h, d = (
        names.index(k) for k in ("native", s + ".source", s + ".all", s + ".allOff")
    )
    winners = y[..., 3].astype(int)
    tied = y[..., 5] == y[..., 6]
    won = stats.wins(y)
    wrong = int(won[n, 0])
    check(won[n].sum() == 1 and (won[n] != won[l]).all(), "original reversal")
    exact = not tied[[n, l]].any() and np.array_equal(winners[n], winners[l, ::-1])
    cols = [
        "native",
        "source",
        "all",
        "allOff",
        *(k + side for k in CUTS for side in ("Only", "Stop")),
        *STAGES,
    ]
    if not st:
        cols.extend(
            ("rest", "p123", "pOff", "pairOnly", "pairStop", "pairRead", "pairBlock")
        )
    idx = [names.index(k if k == "native" else s + "." + k) for k in cols]
    out = {
        "indices": indices,
        "letters": letters,
        "target": letters[5 * cue],
        "source": s,
        "exact": bool(exact),
        "winners": dict(zip(cols, winners[idx].tolist(), strict=True)),
        "ties": dict(zip(cols, tied[idx].tolist(), strict=True)),
        "wins": dict(zip(cols, won[idx].tolist(), strict=True)),
    }
    if exact:
        gaps = y[..., 0] - y[..., 9 + wrong]
        precise = y[..., 11] - y[..., 14 + wrong]
        check((gaps[n] * gaps[l] < 0).all() and gaps[n, wrong] < 0, "fixed comparison")
        for key, v in (("nativeGap", gaps), ("highGap", precise)):
            table = dict(zip(cols, v[idx].tolist(), strict=True))
            table["arithmetic"] = (v[h] + v[d] - v[n]).tolist()
            out[key] = table
        out["competitor"] = int(winners[n, wrong])
    return out


def cases(y, s, historical=False):
    names = p.OLD if historical else p.ARMS
    first, second = stats.outcomes(y[0], y[names.index(s + ".source")])
    out = []
    for stem, panel, q, z in np.argwhere(first).tolist():
        cue = 1 if historical else q
        part = p.prev.Panel(1) if historical else p.Panel(0)
        word = part.words(12 * (stem // 96) + 8 * panel + cue)[stem % 96][z]
        row = y[:, stem, panel, q, z]
        out.append(
            case_data(row, names, s, historical, [stem, panel, cue, z], word, cue)
        )
    check(
        len(out) == second["reverse"]
        and sum(c["exact"] for c in out) == second["exact"],
        "all switches",
    )
    return out


def summary(y, counts):
    info = old.eligibility(y)
    flips, dec = decisions(y)
    info["overlap"] = {s: overlap(flips, dec, s, info["eligible"]) for s in p.SITES}
    info["decisions"] = dec
    info["cases"] = [t for s in p.SITES for t in cases(y, s)]
    for m in ("near", "far", "rival"):
        info[m] = magnitude(y, m, counts, info["eligible"])
    return info


def agreement(contexts, s):
    tracks = [t[m]["bySource"][s] for t in contexts for m in ("near", "far")]
    decisions = [c["overlap"][s] for c in contexts]
    return {
        "common": sorted(set.intersection(*(set(t["passed"]) for t in tracks))),
        "pattern": all(t["pattern"] for t in decisions),
        "mediatesDecisions": all("38Att" in t["passed"] for t in decisions),
        "count": sum(len(g) for t in tracks + decisions for g in t["tests"].values()),
    }


def run(root):
    jobs, hashes, prior = zip(
        *(verify.validate(root, j) for j in range(3)), strict=True
    )
    check(
        all(
            x["weights"] == jobs[0]["weights"] and x["factors"] == jobs[0]["factors"]
            for x in jobs
        ),
        "same model",
    )
    ys, replay = verify.arrange(jobs)
    counts = old.resample_counts(stats.old.draws(p))
    contexts = [summary(y, counts) for y in ys]
    results = {s: agreement(contexts, s) for s in p.SITES}
    size = sum(g["count"] for g in results.values())
    check(size < p.FAMILY and p.FAMILY == stats.p.FAMILY, "family")
    repeats = cases(replay, "late", True)
    check(len(repeats) == 4 and sum(c["exact"] for c in repeats) == 3, "prior cohort")
    return {
        "spec": p.spec(),
        "tokens": verify.TOKENS,
        "sources": list(hashes),
        "prior": list(prior),
        "arms": p.ARMS,
        "contexts": contexts,
        "results": results,
        "count": size,
        "replay": repeats,
    }


if __name__ == "__main__":
    doc = run(p.ROOT)
    stats.write(p.ROOT / "pivot-funnel.json", doc)
    print(doc["results"])
    for x in doc["contexts"]:
        print(
            x["eligible"],
            x["bad"],
            [x["decisions"][s + ".source"]["reverse"] for s in p.SITES],
        )
