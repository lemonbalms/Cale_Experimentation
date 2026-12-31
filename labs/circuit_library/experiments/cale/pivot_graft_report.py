"""Signed, source-paired tests of letter-specific transport and cancellation."""

import json

import numpy as np

from experiments.cale import full
from experiments.cale import pivot_concord_report as lengths
from experiments.cale import pivot_graft as p
from experiments.cale import pivot_graft_verify as verify
from experiments.cale import pivot_littoral_report as intervals
from experiments.cale import pivot_parity_losses as losses
from experiments.cale import pivot_strait_report as core
from experiments.cale.causal_stats import check

HOME = ("remove", "reverse", "homeQ", "homeL")
IDENTITY = (
    "sameAdd",
    "sameLoss",
    "sameSign",
    "sizeSameAdd",
    "sizeSameLoss",
    "beyondAll",
)
CROSS = (
    "crossAdd",
    "crossLoss",
    "crossSign",
    "sizeCrossAdd",
    "sizeCrossLoss",
    "crossBeyondAll",
)
NOVEL = (
    "novelAdd",
    "novelLoss",
    "novelSign",
    "novelOverSame",
    "novelMatched",
    "novelBeyond",
)
OFFSET = ("onlyD", "smaller", "phiD", "halfOffset")
GROUPS = {
    "home": HOME,
    "same": IDENTITY[:3],
    "matched": IDENTITY[3:],
    "portable": HOME + IDENTITY,
    "wording": HOME + IDENTITY + CROSS,
    "novel": NOVEL,
    "specific": HOME + IDENTITY + NOVEL + ("specificity",),
    "offset": OFFSET,
}
STRATA = ("nearOther", "nearRival", "farOther", "farRival")
RESCUES = {
    "cut": "sameP",
    "flip": "sameP",
    "sameN": "sameP",
    "crossN": "crossP",
    "novelN": "sameP",
    "size_sameN": "size_sameP",
    "drop8": "sameP",
}
SCALED = (
    "phiM",
    "phiQ",
    "phiL",
    "phiD",
    "offsetM",
    "offsetQ",
    "offsetL",
    "offset",
    "halfOffset",
)


def shapley(scores):
    """Use integer weights until the final division, with M as the low bit."""
    y = [scores[k] for k in p.MASKS]
    numerators = []
    for bit in (1, 2, 4, 8):
        n = sum(
            (3 if k.bit_count() in (0, 3) else 1) * (y[k] - y[k | bit])
            for k in range(16)
            if not k & bit
        )
        numerators.append(n)
    check(
        np.allclose(sum(numerators), 12 * (y[0] - y[-1]), atol=1e-9, rtol=0),
        "additive attribution",
    )
    return numerators


def span(f, name):
    return (f[name + "P"] - f[name + "N"]) / 2


def contrasts(f, g):
    x, cut = f["native"], f["cut"]
    own, cross, novel, query, layout = [span(f, "size_" + k) for k in p.SOURCES]
    alt, _, uv, uq, ul = [span(g, "size_" + k) for k in p.SOURCES]
    high = np.maximum.reduce([abs(novel), abs(query), abs(layout)])
    m, q, l, d = shapley(f)
    a = x - f["drop8"]
    total = x - f["drop15"]
    return {
        "remove": x - cut,
        "reverse": x - f["flip"],
        "homeQ": f["homeQ"] - f["flip"],
        "homeL": f["homeL"] - f["flip"],
        "sameAdd": f["sameP"] - cut,
        "sameLoss": cut - f["sameN"],
        "sameSign": span(f, "same"),
        "crossAdd": f["crossP"] - cut,
        "crossLoss": cut - f["crossN"],
        "crossSign": span(f, "cross"),
        "sizeSameAdd": f["size_sameP"] - cut,
        "sizeSameLoss": cut - f["size_sameN"],
        "sizeCrossAdd": f["size_crossP"] - cut,
        "sizeCrossLoss": cut - f["size_crossN"],
        "beyondQuery": own - abs(query),
        "beyondOrder": own - abs(layout),
        "beyondNovel": own - abs(novel),
        "beyondAll": own - high,
        "crossBeyondAll": cross - high,
        "novelAdd": g["novelP"] - g["cut"],
        "novelLoss": g["cut"] - g["novelN"],
        "novelSign": span(g, "novel"),
        "novelOverSame": span(g, "novel") - abs(span(g, "same")),
        "novelMatched": uv,
        "novelBeyond": uv - np.maximum.reduce([abs(alt), abs(uq), abs(ul)]),
        "specificity": np.minimum(own - abs(novel), uv - abs(alt)),
        "onlyD": a,
        "full": total,
        "smaller": a - total,
        "push": f["drop7"] - f["drop15"],
        "offset": -(m + q + l) / 12,
        "halfOffset": -(m + q + l + d / 2) / 12,
        "phiM": m / 12,
        "phiQ": q / 12,
        "phiL": l / 12,
        "phiD": d / 12,
        "offsetM": -m / 12,
        "offsetQ": -q / 12,
        "offsetL": -l / 12,
        "weight": x - f["weight"],
        "weightDiff": f["weight"] - f["drop15"],
        "nonlinear": total - sum(x - f["drop" + str(bit)] for bit in (1, 2, 4, 8)),
        "readHalf": a - (x - cut) / 2,
        "carryHalf": f["sameP"] - cut - (x - cut) / 2,
    }


def admissible(key, home, transfer, dose):
    if key in HOME or key in p.TESTS[p.TESTS.index("onlyD") : -1]:
        return home and (key not in p.MATCH or dose[key]["valid"])
    if not transfer:
        return False
    if key not in (
        "sizeSameAdd",
        "sizeSameLoss",
        "sizeCrossAdd",
        "sizeCrossLoss",
        "beyondQuery",
        "beyondOrder",
        "beyondNovel",
        "beyondAll",
        "crossBeyondAll",
        "novelMatched",
        "novelBeyond",
        "specificity",
    ):
        return True
    need = {
        "sizeSameAdd": ("sameP",),
        "sizeSameLoss": ("sameN",),
        "sizeCrossAdd": ("crossP",),
        "sizeCrossLoss": ("crossN",),
    }
    if key not in need:
        parts = {
            "beyondQuery": ("same", "query"),
            "beyondOrder": ("same", "order"),
            "beyondNovel": ("same", "novel"),
            "specificity": ("same", "novel"),
            "beyondAll": ("same", "query", "order", "novel"),
            "crossBeyondAll": ("cross", "query", "order", "novel"),
            "novelMatched": ("novel",),
            "novelBeyond": ("novel", "query", "order", "same"),
        }
        need[key] = tuple(k + s for k in parts[key] for s in ("P", "N"))
    return all(dose["size_" + v]["valid"] for v in need[key])


def strata(y, rival):
    a = y["native"]
    strict = losses.strict(a)
    near = (a[:, 4] - a[:, 5]) <= 1
    runner = a[:, 3] == rival
    out = {}
    for k in STRATA:
        group = (
            strict & (near == k.startswith("near")) & (runner == k.endswith("Rival"))
        )
        base = a[group]
        events = {}
        for src, recovery in RESCUES.items():
            changed = y[src][group]
            counts = losses.classify(base, changed, y[recovery][group])
            events[src] = {"eligibleWins": len(base), **counts}
        out[k] = events
    return out


def judge(y, extra, rival, home, transfer, dose):
    f, g = [{k: v[:, 0] - v[:, 1] for k, v in rows.items()} for rows in (y, extra)]
    d = contrasts(f, g)
    check(tuple(d) == p.TESTS, "registered contrasts")
    tests = core.signed_tests(d, True, p.TESTS, p.FAMILY)
    for key, item in tests.items():
        if not admissible(key, home, transfer, dose):
            for side in item.values():
                side["passed"] = False
    gates = {
        k: all(tests[t]["positive"]["passed"] for t in keys)
        for k, keys in GROUPS.items()
    }
    series = {
        **d,
        **{"gap." + k: v for k, v in f.items()},
        **{"uv." + k: v for k, v in g.items()},
    }
    events = {k: core.old.transitions(y["native"], v) for k, v in y.items()}
    bins = strata(y, rival)
    for src, back in RESCUES.items():
        a = core.add_fields([bins[k][src] for k in STRATA])
        check(
            a["lost"] == events[src]["lost"]
            and a["lost"] - a["back"] + a["newLoss"] == events[back]["lost"],
            "repair identity",
        )
    tops = {
        k: int(((y[k][:, 4] > y[k][:, 5]) & (v.max(1) == y[k][:, 4])).sum())
        for k, v in extra.items()
    }
    return {
        "events": events,
        "strata": bins,
        "novelTop": tops,
        "tests": tests,
        "gates": gates,
        "means": {k: float(v.mean()) for k, v in series.items()},
    }, series


def assemble_cell(jobs, i, z, baseline):
    b, c, w, q = p.indices(i)
    quartet = (
        i,
        i ^ 1,
        p.donor(i),
        p.donor(i) ^ 1,
        p.donor(i) ^ 2,
        p.donor(i) ^ 3,
        p.donor(i, True),
        p.donor(i, True) ^ 1,
    )
    ready = [
        all(baseline[n][s]["ok"] for n in pair for s in (0, 1))
        for pair in (quartet[:2], quartet[2:4], quartet[4:6], quartet[6:])
    ]
    home, transfer = ready[0], all(ready)
    row = {
        "row": i,
        "block": b + 1,
        "context": c,
        "word": p.LABELS[w],
        "cue": ("first", "last")[q],
        "placement": z,
        "home": home,
        "transfer": transfer,
        "quartets": ready,
    }
    dose = {
        k: lengths.matching(np.stack([r[i]["dose"][k] for r in jobs])[:, z::2, :])
        for k in p.MATCH
    }
    row["dose"] = dose
    rival = np.array([ord(pair[z]) - 33 for pair in p.rival(i)])
    data = {}
    for stage in p.READS:
        y = {k: core.interleave([r[i][stage][k] for r in jobs], z) for k in p.NAMES}
        g = {
            k: core.interleave([r[i]["novel"][stage][k] for r in jobs], z)
            for k in p.AUX
        }
        row[stage], data[stage] = judge(y, g, rival, home, transfer, dose)
    return row, data


def decoding(jobs, i):
    data = (
        np.stack([r[i]["signals"] for r in jobs])[:, ::2]
        .transpose(1, 0, 2, 3)
        .reshape(96, 2, 26)
    )
    letters = [np.array([ord(pair[z][0]) - 65 for pair in p.words(i)]) for z in (0, 1)]
    x = data[:, 1]
    hi, lo = [x[np.arange(96), v, None] for v in letters]
    return int((((x >= hi).sum(1) == 1) & ((x <= lo).sum(1) == 1)).sum())


def summarize(cells, weights):
    rows = [r for r, _ in cells]
    check(
        len(rows) == 16 and [r["block"] for r in rows] == [1] * 8 + [2] * 8,
        "bundle order",
    )
    summary = {k: sum(r[k] for r in rows) for k in ["home", "transfer"]}
    summary["dose"] = {}
    for k in p.MATCH:
        v = [r["dose"][k] for r in rows]
        summary["dose"][k] = {
            "min": min(t["min"] for t in v),
            "max": max(t["max"] for t in v),
            "failed": sum(t["failed"] for t in v),
            "total": sum(t["total"] for t in v),
        }
    for stage in p.READS:
        keys = list(cells[0][1][stage])
        matrix = np.array([[s[stage][k] for k in keys] for _, s in cells]).transpose(
            0, 2, 1
        )
        matrix = matrix.reshape(2, 8, 96, -1).mean(1).reshape(192, -1)
        scale = np.array([12 if k in SCALED else 1 for k in keys])
        # Integer multiplicities plus a common denominator for the Shapley terms.
        for k in SCALED:
            j = keys.index(k)
            nums = np.array([s[stage][k] * 12 for _, s in cells])
            matrix[:, j] = nums.reshape(2, 8, 96).mean(1).reshape(-1)
        ci = intervals.paired_interval(weights, matrix) / scale[:, None]
        values = [r[stage] for r in rows]
        summary[stage] = {
            "ci": dict(zip(keys, ci.tolist(), strict=True)),
            "counts": {
                k: [
                    sum(d["tests"][k][side]["passed"] for d in values)
                    for side in ("positive", "negative")
                ]
                for k in p.TESTS
            },
            "gates": {k: sum(d["gates"][k] for d in values) for k in GROUPS},
            "events": {
                k: core.add_fields([d["events"][k] for d in values]) for k in p.NAMES
            },
            "strata": {
                s: {
                    k: core.add_fields([d["strata"][s][k] for d in values])
                    for k in RESCUES
                }
                for s in STRATA
            },
            "novelTop": core.add_fields([d["novelTop"] for d in values]),
        }
    return summary


def run(root=p.ROOT):
    jobs, doc = verify.load(root)
    base = [[core.baseline(jobs, i, z) for z in (0, 1)] for i in range(p.CELLS)]
    cells = [assemble_cell(jobs, i, z, base) for i in range(p.HOLDOUT) for z in (0, 1)]
    rows = [r for r, _ in cells]
    count = sum(
        len(v) for r in rows for stage in p.READS for v in r[stage]["tests"].values()
    )
    check(count == p.TAILS, "registered test count")
    weights = core.draws(p)
    summary = [
        summarize([cell for cell in cells if cell[0]["context"] == c], weights)
        for c in range(3)
    ]
    decoded = [
        sum(decoding(jobs, i) for i in range(0, p.CELLS, 2) if p.indices(i)[1] == c)
        for c in range(7)
    ]
    confirmed = {
        k: all(summary[c]["live"]["gates"][k] == 16 for c in (0, 2)) for k in GROUPS
    }
    doc.update(
        summary=summary,
        rows=rows,
        confirmed=confirmed,
        tails=count,
        decoded=decoded,
        baseline=base,
    )
    return doc


if __name__ == "__main__":
    doc = core.old.stable(run())
    full.atomic(
        p.ROOT / "pivot-graft.json",
        json.dumps(doc, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n",
    )
    print(doc["decoded"], doc["confirmed"])
    print([v["live"]["gates"] for v in doc["summary"]])
