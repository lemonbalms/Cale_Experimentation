"""Factorial contrasts for a matched head transplant and its complement."""

import json

import numpy as np

from experiments.cale import pivot_crossroads_factor as design
from experiments.cale import pivot_crossroads_report as r
from experiments.cale.causal_stats import check

p, stats = r.p, r.stats


def interaction(g):
    a, b, h, rest = g
    additive = h + rest - a
    total = stats.count((b - a) ** 2)
    heads = stats.count((b - h) ** 2)
    other = stats.count((b - rest) ** 2)
    err = stats.count((b - additive) ** 2)
    tests = {
        "beatsHeads": stats.sign(heads - err),
        "beatsRest": stats.sign(other - err),
        "small": stats.sign(total - 10 * err),
        "large": stats.sign(10 * err - total),
    }
    denom = float(total.sum())
    check(denom > 0, "no source movement")
    return {
        "tests": tests,
        "relativeError": {
            k: float(x.sum() / denom)
            for k, x in zip(("heads", "rest", "sum"), (heads, other, err), strict=True)
        },
        "meanAbsoluteInteraction": float(np.abs(b - additive).mean()),
        "smallAndBetter": all(
            tests[k]["pass"] for k in ("beatsHeads", "beatsRest", "small")
        ),
        "large": tests["large"]["pass"],
    }


def classify(rows):
    # Shape: [native, source, heads, rest] x exact pairs x wording.
    a, b, h, rest = rows
    check((a * b < 0).all() and (a[:, 0] * a[:, 1] < 0).all(), "no strict exchange")
    pred = h + rest - a

    def ok(x):
        return (b * x > 0).all(1)

    heads, other, add = map(ok, (h, rest, pred))
    interaction = b - pred
    return {
        "pairs": len(a),
        "headsOnly": int((heads & ~other).sum()),
        "restOnly": int((other & ~heads).sum()),
        "both": int((heads & other).sum()),
        "neither": int((~heads & ~other).sum()),
        "add": int(add.sum()),
        "addWhenNeither": int((add & ~heads & ~other).sum()),
        "needsInteraction": int((~add).sum()),
        "tiePairs": int((pred == 0).any(1).sum()),
        "directions": 2 * len(a),
        "tie": int((pred == 0).sum()),
        "wrong": int((pred * b < 0).sum()),
        "overshoot": int(((pred * b > 0) & (np.abs(pred) > np.abs(b))).sum()),
        "opposed": int((interaction * (b - a) < 0).sum()),
    }


def strict_cases(y, part, new):
    flip, raw = stats.outcomes(y[0], y[1])
    exact = (
        flip
        & (y[:2, ..., 5] > y[:2, ..., 6]).all((0, -1))
        & (y[0, ..., 3] == y[1, ..., ::-1, 3]).all(-1)
    )
    check(int(exact.sum()) == raw["exact"], "rank selection")
    fixed = []
    near = []
    for stem, panel, cue, place in np.argwhere(exact).tolist():
        idx = 12 * (stem // 96) + 8 * panel + cue
        word = part.words(idx)[stem % 96][place]
        values = y[:, stem, panel, cue, place]
        w = int(stats.wins(values[0, 0]))
        check(values[0, 1 - w, 3] == ord(word[5 * cue]) - 33, "label")
        match = values[0, w, 3] == ord(word[1 if cue == 0 else 4]) - 33
        if match:
            near.append(values[..., 0] - values[..., 1])
        if new:
            competitor = values[..., 9 + w]
            check(
                competitor[0, w] == values[0, w, 5]
                and competitor[1, 1 - w] == values[1, 1 - w, 5]
                and (not match or np.array_equal(competitor, values[..., 1])),
                "same wrong winner",
            )
            fixed.append(values[..., 0] - competitor)

    def summary(x):
        return classify(np.asarray(x, dtype=float).reshape(-1, 4, 2).transpose(1, 0, 2))

    result = {
        "allReversals": raw["reverse"],
        "exact": raw["exact"],
        "near": summary(near),
    }
    if new:
        result["any"] = summary(fixed)
    return result


def measure(y, part, new):
    out = r.eligibility(y)
    for metric, col in stats.METRICS.items():
        out[metric] = interaction(y[..., 0] - y[..., col])
    out["decisions"] = strict_cases(y, part, new)
    return out


def evaluate(panels):
    def gate(key):
        return all(
            row["eligible"] and row[m][key] for row in panels for m in stats.METRICS
        )

    return {
        "rows": panels,
        "smallAndBetter": gate("smallAndBetter"),
        "large": gate("large"),
    }


def historical(root):
    rows = []
    for i in range(2):
        part = stats.p.Shard(i)
        y, md = stats.inputs(root, part, True)
        arms = stats.p.DIRECT + stats.p.PATHS[2:]
        a = y[
            [
                arms.index(k)
                for k in ("native", "late", "heads.all.only", "heads.all.closed")
            ]
        ]
        v = measure(a[:, :, [0, 2]], part, False)
        v["sources"] = md["hashes"]
        rows.append(v)
    return evaluate(rows)


def run(root):
    doc = json.loads((root / "pivot-crossroads.json").read_bytes())
    check(doc["spec"] == p.spec() and doc["arms"] == list(p.ARMS), "anchor")
    jobs, hashes = zip(*(r.validate(root, j) for j in range(3)), strict=True)
    check(doc["sources"] == list(hashes), "sources")
    fresh = r.arrange(jobs)
    out = {
        "plan": p.lab_plan.digest(design.PLAN),
        "historical": historical(root),
        "sources": list(hashes),
    }
    for s in p.SITES:
        indices = [
            p.ARMS.index(k)
            for k in ("native", s + ".source", s + ".all", s + ".allOff")
        ]
        data = [measure(y[indices], p.Panel(i), True) for i, y in enumerate(fresh)]
        for i, v in enumerate(data):
            c = doc["contexts"][i]
            check(
                v["eligible"] == c["eligible"]
                and v["decisions"]["allReversals"]
                == c["decisions"][s + ".source"]["reverse"],
                "agreement",
            )
        out[s] = evaluate(data)
    return out


if __name__ == "__main__":
    report = run(p.ROOT)
    stats.write(p.ROOT / "pivot-crossroads-factor.json", report)
    for name in ("historical", *p.SITES):
        print(name, report[name]["smallAndBetter"], report[name]["large"])
