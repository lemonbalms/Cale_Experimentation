"""Strict per-condition tests and paired estimates for overlapping head readouts."""

import json

import numpy as np

from experiments.cale import full
from experiments.cale import pivot_alphabet_report as prior
from experiments.cale import pivot_concord as p
from experiments.cale import pivot_concord_verify as verify
from experiments.cale.causal_stats import check

core = prior.core
GATES = ("repeat", "specific", "near", "joint")
PRIMARY = ("put", "back")
MATCH = {
    "matchedPeer": "alignedPeer",
    "matchedShift": "alignedShift",
    "matchedResidual": "alignedOrthogonal",
    "matchedNearFar": "alignedFar",
}


def matching(x):
    a, b, c = x.reshape(-1, 3).T
    zero = (a <= 0) | (b <= 0)
    ratio = np.divide(c, a, out=np.zeros_like(a), where=a > 0)
    bad = zero | (ratio < 1 - p.LIMIT) | (ratio > 1 + p.LIMIT)
    return {
        "total": len(a),
        "failed": int(bad.sum()),
        "missing": int(zero.sum()),
        "min": float(ratio.min()),
        "max": float(ratio.max()),
        "valid": not bad.any(),
        "mean": [float(k.mean()) for k in (a, b, c)],
    }


def contrasts(v, native):
    j, a, b, d = [v[k] for k in ("both", "both7", "both6", "bothOff")]
    x, y, z = v["restore"], v["cut"], v["six"]
    out = {
        **prior.contrasts(v),
        "matchedPeer": v["alignedPeer"] - y,
        "matchedShift": v["alignedShift"] - y,
        "residual": v["orthogonal"] - y,
        "matchedResidual": v["alignedOrthogonal"] - y,
        "nearLoss": x - v["near"],
        "nearFar": v["far"] - v["near"],
        "matchedNearFar": v["alignedFar"] - v["near"],
        "sixPositive": z,
        "sixLoss": z - v["sixOff"],
        "bothPositive": j,
        "bothAboveSeven": j - x,
        "bothAboveSix": j - z,
        # For a native gap subtract the shared baseline once, leaving a null check.
        "nonadditive": j - x - z + (x if native else 0),
        "off7": j - a,
        "off6": j - b,
        "bothOff7": b - d,
        "bothOff6": a - d,
        "jointHalf": j / 2 - d,
        "doubleCost": a + b - j - d,
    }
    check(tuple(out) == p.CONTRASTS, "signed outputs")
    return out


def decisions(pos, native):
    def all_ok(*keys):
        return all(pos[key] for key in keys)

    return {
        "repeat": all_ok(*p.prior.TESTS),
        "specific": all_ok(
            "positive", "loss", "matchedPeer", "matchedShift", "matchedResidual"
        ),
        "near": all_ok("positive", "nearLoss", "nearFar", "matchedNearFar"),
        "joint": all_ok(
            "positive",
            "loss",
            "sixPositive",
            "sixLoss",
            "bothPositive",
            "off7",
            "off6",
            "bothOff7",
            "bothOff6",
            "jointHalf",
        )
        and (native or all_ok("bothAboveSeven", "bothAboveSix")),
    }


def sites(y, raw):
    def gap(q, k, v):
        x = y[p.arm("restore", q, k, v)]
        return x[:, 0] - x[:, 1]

    def j(v):
        def i(k):
            return gap(1, k, "none") - gap(0, k, "none") + gap(0, k, v) - gap(1, k, v)

        return i("all") - i("none")

    whole = raw["whole"]
    out = {}
    for name in PRIMARY:
        value = raw[name]
        out[name] = {"positive": value, "half": value - whole / 2}
        for s in p.SOURCES[2:]:
            control = j(s) if name == "put" else whole - j("no_" + s)
            out[name][s] = value - control
    return out


def transitions(y, e):
    native, swap, undo = [
        y[p.arm(e, *a)]
        for a in ((0, "none", "none"), (1, "all", "all"), (1, "all", "no_late"))
    ]
    a, b, c = [core.old.metrics(v)[:, 3] > 0 for v in (native, swap, undo)]
    return {
        "native": core.old.transitions(y["native"], native),
        "swap": core.old.transitions(native, swap),
        "recovered": int((a & ~b & c).sum()),
        "newLoss": int((a & b & ~c).sum()),
    }


def lost_sets(y):
    def win(e, *corner):
        return core.old.metrics(y[p.arm(e, *corner)])[:, 3] > 0

    baseline = win("restore", *p.CORE[0])
    out = {}
    for label, arms, corner in (
        ("weight", ("cut", "sixOff", "bothOff"), p.CORE[0]),
        ("swap", ("restore", "six", "both"), (1, "all", "all")),
    ):
        bits = sum((~win(e, *corner)).astype(int) << i for i, e in enumerate(arms))
        out[label] = {str(k): int(((bits == k) & baseline).sum()) for k in range(8)}
    loss = baseline & ~win("restore", 1, "all", "all")
    pair = win("restore", 1, "all", "no_late")
    single = win("restore", 1, "all", "no_assistant")
    other = win("restore", 1, "all", "no_user")
    out["repair"] = {
        k: int((loss & mask).sum())
        for k, mask in {
            "common": pair & single,
            "pairOnly": pair & ~single,
            "singleOnly": single & ~pair,
            "user": other,
            "neither": ~pair & ~single,
        }.items()
    }
    return out


def measure(y, eligible, matched):
    raw = {e: prior.effects(y, e) for e in p.STATES}
    checks = {}
    series = {}
    for key in p.EFFECTS:
        v = {e: s[key] for e, s in raw.items()}
        native = key in ("gap", "margin")
        if native:
            check(
                all(
                    np.array_equal(v[a], v[b])
                    for a, b in (
                        ("restore", "six"),
                        ("restore", "both"),
                        ("cut", "both7"),
                        ("sixOff", "both6"),
                    )
                ),
                "native",
            )
        d = contrasts(v, native)
        tests = core.signed_tests(d, eligible, p.CONTRASTS, p.FAMILY)
        for k, control in MATCH.items():
            if not matched[control]:
                for side in tests[k].values():
                    side["passed"] = False
        pos = {k: r["positive"]["passed"] for k, r in tests.items()}
        checks[key] = {"tests": tests, **decisions(pos, native)}
        series.update({key + ".value." + e: x for e, x in v.items()})
        series.update({key + ".contrast." + k: x for k, x in d.items()})
    for key, d in sites(y, raw["restore"]).items():
        name = key + "Site"
        t = core.signed_tests(d, eligible, p.SOURCES, p.FAMILY)
        checks[name] = {
            "tests": t,
            "passed": all(t[k]["positive"]["passed"] for k in p.SOURCES[:4]),
        }
        series.update({name + "." + k: x for k, x in d.items()})
    return {
        "checks": checks,
        "events": {e: transitions(y, e) for e in p.STATES},
        "lossSets": lost_sets(y),
        "means": {k: float(v.mean()) for k, v in series.items()},
    }, series


def cell(jobs, i, z):
    b, c, w, q = p.indices(i)
    ref = core.baseline(jobs, i, z)
    ready = ref["ok"] and core.baseline(jobs, i ^ 1, z)["ok"]
    dose = {
        name: matching(
            np.stack([job[i]["matched"][name] for job in jobs])[:, :, z::2, :]
        )
        for name in p.MATCHES
    }
    row = {
        "row": i,
        "placement": z,
        "block": b + 1,
        "context": c,
        "word": p.LABELS[w],
        "code": p.last.CODES[c][z],
        "cue": ("first", "last")[q],
        "eligible": ready,
        "baseline": ref,
        "dose": dose,
    }
    series = {}
    for stage in p.READS:
        y = {
            arm: core.interleave([job[i][stage][arm] for job in jobs], z)
            for arm in p.NAMES
        }
        row[stage], series[stage] = measure(
            y, ready, {k: v["valid"] for k, v in dose.items()}
        )
    return row, series


def totals(rows, stage):
    details = [x[stage] for x in rows]
    events = {}
    for e in p.STATES:
        bundle = [x["events"][e] for x in details]
        events[e] = {
            k: core.add_fields([r[k] for r in bundle]) for k in ("native", "swap")
        }
        events[e].update(
            {k: sum(r[k] for r in bundle) for k in ("recovered", "newLoss")}
        )
    grouped = {
        k: core.add_fields([x["lossSets"][k] for x in details])
        for k in ("weight", "swap", "repair")
    }
    for k, arms in (
        ("weight", ("cut", "sixOff", "bothOff")),
        ("swap", ("restore", "six", "both")),
    ):
        for i, e in enumerate(arms):
            check(
                sum(v for key, v in grouped[k].items() if int(key) & (1 << i))
                == events[e]["native" if k == "weight" else "swap"]["lost"],
                "loss partition",
            )
    check(
        grouped["repair"]["common"] + grouped["repair"]["pairOnly"]
        == events["restore"]["recovered"],
        "same recoveries",
    )
    return events, grouped


def summarize(cells, weights):
    rows = [r for r, _ in cells]
    check([r["block"] for r in rows] == [1] * 8 + [2] * 8, "blocks")
    doc = {"eligible": sum(r["eligible"] for r in rows), "dose": {}}
    for m in p.MATCHES:
        data = [r["dose"][m] for r in rows]
        doc["dose"][m] = {
            **{k: sum(a[k] for a in data) for k in ("total", "failed", "missing")},
            "min": min(a["min"] for a in data),
            "max": max(a["max"] for a in data),
            "mean": np.mean([a["mean"] for a in data], axis=0).tolist(),
        }
    for stage in p.READS:
        keys = list(cells[0][1][stage])
        grid = np.stack(
            [np.stack([v[stage][k] for k in keys], axis=1) for _, v in cells]
        )
        matrix = grid.reshape(2, 8, 96, -1).mean(1).reshape(192, -1)
        ci = dict(
            zip(keys, prior.last.paired_interval(weights, matrix).tolist(), strict=True)
        )
        checks = [r[stage]["checks"] for r in rows]
        counts = {}
        for key, obj in checks[0].items():
            counts[key] = {
                k: sum(x[key][k] for x in checks) for k in obj if k != "tests"
            }
            counts[key]["tests"] = {
                t: [
                    sum(x[key]["tests"][t][side]["passed"] for x in checks)
                    for side in ("positive", "negative")
                ]
                for t in obj["tests"]
            }
        both = {
            gate: sum(all(x[k][gate] for k in PRIMARY) for x in checks)
            for gate in GATES
        }
        both["site"] = sum(
            all(x[k + "Site"]["passed"] for k in PRIMARY) for x in checks
        )
        events, loss_sets = totals(rows, stage)
        doc[stage] = {
            "ci": ci,
            "counts": counts,
            "both": both,
            "events": events,
            "lossSets": loss_sets,
        }
    return doc


def run(root=p.ROOT):
    jobs, doc = verify.load(root)
    cells = [cell(jobs, i, z) for i in range(p.CELLS) for z in (0, 1)]
    rows = [r for r, _ in cells]
    count = sum(
        len(t)
        for r in rows
        for s in p.READS
        for v in r[s]["checks"].values()
        for t in v["tests"].values()
    )
    check(count == p.TAILS, "test family")
    weights = core.draws(p)
    summary = [
        summarize([x for x in cells if x[0]["context"] == c], weights) for c in range(3)
    ]
    doc.update(
        rows=rows,
        summary=summary,
        tails=count,
        confirmed={
            k: all(summary[c]["live"]["both"][k] == 16 for c in (0, 2))
            for k in (*GATES, "site")
        },
    )
    return doc


if __name__ == "__main__":
    doc = core.old.stable(run())
    full.atomic(
        p.ROOT / "pivot-concord.json",
        json.dumps(doc, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n",
    )
    print(doc["confirmed"], [s["live"]["both"] for s in doc["summary"]])
