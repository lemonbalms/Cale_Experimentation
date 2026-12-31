"""Paired source interventions and bidirectional lexical contrasts, studies 694-697."""

import json
from itertools import product

import numpy as np

from experiments.cale import full
from experiments.cale import pivot_concord_report as lengths
from experiments.cale import pivot_littoral_report as intervals
from experiments.cale import pivot_parity_losses as losses
from experiments.cale import pivot_phrasing as p
from experiments.cale import pivot_phrasing_code as coding
from experiments.cale import pivot_phrasing_verify as verify
from experiments.cale import pivot_strait_report as core
from experiments.cale.causal_stats import check

STAGES = ("post", *p.READS)
ID = {k: p.arm(*v) for k, v in p.CONDITIONS.items()}
ANCHORS = ("firstLayout", "lastBorder", "swapLoss", "listBorder", "listLayout")
ORIENTATIONS = ((-1, 0, 1), *p.EDGES)


def local(scores):
    """Subtract the Q-by-V interaction with recipient keys, even for restoration."""

    def cost(k, v, g):
        return scores[p.arm(0, g, k, v)] - scores[p.arm(1, g, k, v)]

    def ji(k, v, g=0):
        a = cost("none", v, g) - cost("none", "none", g)
        b = cost(k, v, g) - cost(k, "none", g)
        return b - a, a, b

    whole, a, b = ji("all", "all")
    gate, u, v = ji("all", "all", 1)
    out = {"total": whole, "opposite": gate}
    for side in ("put", "back"):
        r = {
            s: ji("all", s)[0] if side == "put" else whole - ji("all", "no_" + s)[0]
            for s in p.REGIONS
        }
        r.update(
            excess34=r["late"] - r["early"],
            excess59=r["late"] - r["markers"],
            half=r["late"] - whole / 2,
            halfActive=r["active"] - whole / 2,
            lead=r["user"] - r["assistant"],
        )
        out.update({side + "." + k: x for k, x in r.items()})
    joint = {"jointBack." + k[3:]: whole - ji(k, k)[0] for k in p.JOINT}
    out["border"] = joint["jointBack.border"] - joint["jointBack.active"] / 2
    check(tuple(out) == p.LOCAL, "source tests")
    return out, dict(before=a, after=b, opBefore=u, opAfter=v, **joint)


def contributions(gaps, key):
    a = gaps[ID[key]]
    m, l, d, both = (gaps[key + "." + name] for name in p.DROPS)
    pd = (a - d + m - both) / 2
    pm = (a - m + d - both) / 2
    check(np.allclose(pd + pm, a - both, atol=1e-10, rtol=0), "paired identity")
    return {"D": pd, "M": pm, "L": a - l, "offset": -pm - pd / 2}


def downstream(f):
    x, b = f["native"], f[ID["swap"]]
    parts = {k: contributions(f, k) for k in ID}
    d = {
        "flip": x - f["flip"],
        "overL": f["matchL"] - f["flip"],
        "overQ": f["matchQ"] - f["flip"],
        "D": parts["base"]["D"],
        "offset": parts["base"]["offset"],
        "restoreD": f["restoreD"] - b,
        "overRest": f["restoreD"] - f["restoreRest"],
    }
    for side, anchor, sign in (("put", "base", -1), ("back", "swap", 1)):
        orig = f[ID[anchor]]
        for site in p.TARGET:
            name = side + "_" + site
            change = sign * (f[ID[name]] - orig)
            only = sign * (f["only_" + name] - orig)
            effects = {"change": change, "viaD": only, "viaRest": change - only}
            for k in ("D", "L", "M", "offset"):
                effects[k] = sign * (parts[name][k] - parts[anchor][k])
            d.update({side + "." + site + "." + k: v for k, v in effects.items()})
    check(tuple(d) == p.EFFECTS, "downstream tests")
    extra = {
        key + "." + k: v for key in ("base", "swap") for k, v in parts[key].items()
    }
    return d, dict(
        gap=x, swapGap=b, lossGap=x - b, restGap=f["restoreRest"] - b, **extra
    )


def recheck(tests, blocked):
    for k in blocked:
        for decision in tests[k].values():
            decision["passed"] = False


def assess(f, valid, dose, post=False):
    d, extra = local(f)
    if not post:
        other, more = downstream(f)
        d.update(other)
        extra.update(more)
    tests = core.signed_tests(d, valid, tuple(d), p.FAMILY)
    if not post:
        recheck(
            tests, ["over" + k for k in ("Q", "L") if not dose["match" + k]["valid"]]
        )

    def yes(*keys):
        return all(tests[k]["positive"]["passed"] for k in keys)

    flip = bool(
        yes("total", "opposite")
        and extra["before"].mean() < 0 < extra["after"].mean()
        and extra["opBefore"].mean() < 0 < extra["opAfter"].mean()
    )

    def both(*k):
        return all(yes(side + "." + name) for side in ("put", "back") for name in k)

    paired = flip and both("late", "excess34", "excess59")
    gates = {
        "reversal": flip,
        "late": paired,
        "dominant": paired and both("active", "halfActive", "half"),
    }
    if not post:
        gates.update(
            layout=yes("flip", "overQ", "overL"),
            offset=yes("D", "offset"),
            restoreD=yes("restoreD", "overRest"),
        )
    series = d | extra
    return {
        "tests": tests,
        "gates": gates,
        "mean": {k: float(v.mean()) for k, v in series.items()},
    }, series


def choices(y, rival):
    good = losses.strict(y["native"])
    a = y["native"]
    near = a[:, 4] - a[:, 5] <= 1
    runner = a[:, 3] == rival
    ok = {k: losses.strict(v) for k, v in y.items()}
    lost = good & ~ok[ID["swap"]]
    returned = {
        k: lost & ok[p.arm(1, 0, "all", "no_" + k)] for k in (*p.TARGET, *p.CONTROL)
    }
    overlap = {k: int(r.sum()) for k, r in returned.items()}
    overlap["pairOnly"] = int((returned["late"] & ~returned["assistant"]).sum())
    overlap["only61"] = int((returned["assistant"] & ~returned["late"]).sum())
    overlap["both"] = int((returned["assistant"] & returned["late"]).sum())
    events = {}
    follow = [("swap", ID["swap"], ID["back_late"]), ("flip", "flip", "native")]
    for label, src, back in follow:
        for close, second in product((0, 1), repeat=2):
            mask = good & (near == close) & (runner == second)
            stats = losses.classify(a[mask], y[src][mask], y[back][mask])
            if label == "flip":
                for k in ("back", "rivalBack", "newLoss"):
                    del stats[k]
            events[f"{label}.{close}.{second}"] = {"base": int(mask.sum()), **stats}
        check(
            sum(v["lost"] for k, v in events.items() if k.startswith(label))
            == int((good & ~ok[src]).sum()),
            "stratified losses",
        )
    rescues = {
        name: losses.classify(a, y[ID["swap"]], y[arm])
        for name, arm in {
            **{k: ID["back_" + k] for k in p.TARGET},
            **{k: p.arm(1, 0, "all", "no_" + k) for k in p.CONTROL},
            "D": "restoreD",
            "rest": "restoreRest",
            "onlyLate": "only_back_late",
        }.items()
    }
    check(
        all(rescues[k]["back"] == v for k, v in overlap.items() if k in rescues),
        "recovery sets",
    )
    return {
        "strata": events,
        "overlap": overlap,
        "rescue": rescues,
        "events": {
            k: core.old.transitions(a, y[v])
            for k, v in {
                "base": "native",
                "swap": ID["swap"],
                "flip": "flip",
                "restored": ID["back_late"],
            }.items()
        },
    }, {"loss": lost.astype(float), "recovery": returned["late"].astype(float)}


def cell(jobs, part, i, z, baseline):
    b, c, w, q = part.indices(i)
    valid = all(baseline[i ^ k][j]["ok"] for k, j in product(range(2), repeat=2))
    dose = {
        k: lengths.matching(np.stack([r[i]["dose"][k] for r in jobs])[:, z::2, :])
        for k in ("matchQ", "matchL")
    }
    rival = np.array([ord(pair[z]) - 33 for pair in part.rival(i)])
    row = {
        "block": b,
        "context": c,
        "word": w,
        "cue": q,
        "placement": z,
        "valid": valid,
        "baseline": baseline[i][z],
        "dose": dose,
    }
    data = {}
    arr = np.stack([np.asarray(r[i]["post"])[:, z::2] for r in jobs], 2)
    f = {p.arm(*k): v.ravel() for k, v in zip(p.CORNERS, arr, strict=True)}
    row["post"], data["post"] = assess(f, valid, dose, post=True)
    for stage in p.READS:
        y = {k: core.interleave([r[i][stage][k] for r in jobs], z) for k in p.NAMES}
        f = {k: v[:, 0] - v[:, 1] for k, v in y.items()}
        row[stage], data[stage] = assess(f, valid, dose)
        stats, events = choices(y, rival)
        row[stage].update(stats)
        data[stage].update(events)
        data[stage]["lead"] = data[stage]["put.lead"]
    return row, data


def collect(root, parts=range(4)):
    docs = []
    grid = {}
    for j in parts:
        jobs, meta = verify.load(j, root)
        docs.append(meta)
        part = p.Shard(j)
        base = [[core.baseline(jobs, i, z) for z in (0, 1)] for i in range(p.CELLS)]
        for i, z in product(range(p.CELLS), range(2)):
            addr = (*part.indices(i), z)
            check(addr not in grid, "duplicate cell")
            grid[addr] = cell(jobs, part, i, z, base)
            if i % 2 == 0 and z == 0:
                grid[addr][0]["code"] = coding.quartet(jobs, part, i)
        del jobs
    return docs, grid


def estimates(arrays, draws):
    # Preserve all variants in the same resampled stem, from the same block.
    keys = tuple(arrays[0])
    matrix = np.array([[a[k] for k in keys] for a in arrays])
    paired = (
        matrix.reshape(2, -1, len(keys), 96).mean(1).transpose(0, 2, 1).reshape(192, -1)
    )
    return dict(
        zip(keys, intervals.paired_interval(draws, paired).tolist(), strict=True)
    )


def combine(rows):
    first = rows[0]
    counts = {
        k: [
            sum(r["tests"][k][sign]["passed"] for r in rows)
            for sign in ("positive", "negative")
        ]
        for k in first["tests"]
    }
    summary = {"counts": counts}
    if "gates" in first:
        summary["gates"] = core.add_fields([r["gates"] for r in rows])
    if "overlap" in first:
        summary["overlap"] = core.add_fields([r["overlap"] for r in rows])
        for category in ("events", "strata", "rescue"):
            summary[category] = {
                k: core.add_fields([r[category][k] for r in rows])
                for k in first[category]
            }
    return summary


def pool(cells, draws):
    rows, arrays = zip(*cells, strict=True)
    n = len(rows)
    check(
        n in (4, 8, 128)
        and [r["block"] for r in rows] == [0] * (n // 2) + [1] * (n // 2),
        "paired order",
    )
    result = {"cells": n, "valid": sum(r["valid"] for r in rows)}
    for stage in STAGES:
        result[stage] = combine([r[stage] for r in rows])
        result[stage]["ci"] = estimates([a[stage] for a in arrays], draws)
    return result


def pairtests(d, cells, names, layout):
    check(tuple(d) == names, "paired tests")
    valid = all(row["valid"] for row, _ in cells)
    tests = core.signed_tests(d, valid, names, p.FAMILY)
    if not all(row["dose"]["matchL"]["valid"] for row, _ in cells):
        recheck(tests, layout)
    return {"valid": valid, "tests": tests}


def wording(grid, c, q, a, b, weights):
    rows = []
    arrays = []
    for block in (0, 1):
        cells = [grid[block, c, w, q, z] for w in (a, b) for z in (0, 1)]
        one = {}
        for k in p.ENDPOINT:
            x, y, u, v = [s["live"][k] for _, s in cells]
            one[k] = ((u - x) + (v - y)) / 2
        rows.append(pairtests(one, cells, p.ENDPOINT, ("overL",)))
        arrays.append(one)
    return {"blocks": rows, "ci": estimates(arrays, weights), **combine(rows)}


def anchor(grid, c, weights):
    rows = []
    arrays = []
    for block, z in product((0, 1), repeat=2):
        cells = [grid[block, c, w, q, z] for w in (0, 1) for q in (0, 1)]
        a, b, u, v = [s["live"] for _, s in cells]
        d = {
            "firstLayout": u["overL"] - a["overL"],
            "lastBorder": v["border"] - b["border"],
            "swapLoss": (u["loss"] + v["loss"] - a["loss"] - b["loss"]) / 2,
            "listBorder": a["border"] - b["border"],
            "listLayout": b["overL"] - a["overL"],
        }
        rows.append(pairtests(d, cells, ANCHORS, ("firstLayout", "listLayout")))
        arrays.append(d)
    return {"byPlacement": rows, "ci": estimates(arrays, weights), **combine(rows)}


def consistent(panels):
    # Each oriented lexical effect needs two contexts, two panels and two blocks.
    counts = {}
    for q, j in product(range(2), range(7)):
        edges = [
            edge for c in (0, 2) for edge in panels[c]["edges"][q] if edge["slot"] == j
        ]
        check(len(edges) == 4, "both backgrounds")
        counts[f"{q}.{j}"] = {
            k: [sum(r["counts"][k][s] for r in edges) for s in (0, 1)]
            for k in p.ENDPOINT
        }
    return counts


def report(docs, grid):
    verify.sealed(docs)
    check(len(grid) == 384, "coverage")
    weights = core.draws(p)
    result = {"sources": docs, "rows": [row for row, _ in grid.values()]}
    panels = []
    for c in range(3):

        def subset(words, questions, c=c):
            return [
                grid[b, c, w, q, z]
                for b, w, q, z in product(range(2), words, questions, range(2))
            ]

        table = pool(subset(range(16), range(2)), weights)
        table["frames"] = [pool(subset([w], range(2)), weights) for w in range(16)]
        table["questions"] = [
            [pool(subset([w], [q]), weights) for q in range(2)] for w in range(16)
        ]
        table["edges"] = [
            [
                dict(slot=j, left=u, right=v, **wording(grid, c, q, u, v, weights))
                for j, u, v in ORIENTATIONS
            ]
            for q in (0, 1)
        ]
        table["code"] = [
            coding.combine([grid[b, c, w, 0, 0][0]["code"] for b in (0, 1)])
            for w in range(16)
        ]
        table["originals"] = anchor(grid, c, weights)
        panels.append(table)
    result.update(panels=panels, lexical=consistent(panels))
    n = sum(len(r[stage]["tests"]) for r in result["rows"] for stage in STAGES)
    for t in panels:
        n += sum(len(r["tests"]) for q in t["edges"] for e in q for r in e["blocks"])
        n += sum(len(r["tests"]) for r in t["originals"]["byPlacement"])
    check(2 * n == p.TAILS, "test count")
    result["tails"] = p.TAILS
    return result


if __name__ == "__main__":
    doc = core.old.stable(report(*collect(p.ROOT)))
    full.atomic(
        p.ROOT / "pivot-phrasing.json",
        json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n",
    )
    print(doc["tails"])
    for t in doc["panels"]:
        print(t["valid"], t["live"]["gates"], t["live"]["overlap"])
