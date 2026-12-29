"""Test joint restoration before assigning any parameter-level function."""

import json
import sys
from collections import Counter

import numpy as np

from experiments.cale import lookup_report as r
from experiments.cale import preflight
from experiments.cale import tandem_data as data
from experiments.cale import tandem_plan as p
from experiments.cale.causal_stats import check

METRICS = ("score", "choice")
LAYOUTS = ("live", "fixed", "lock", "lock_fixed")
WIN = r.b.common.winner


def lookup(d, u, layout, arm="live"):
    if u != "other" and arm == "live" and layout.startswith("lock"):
        arm = "lock"
    return f"{d}.{u}.{arm}" + (".fixed" if layout.endswith("fixed") else "")


def contrast(x, layout, arm="live"):
    """Each term and its control use the same batch background."""
    o = x["base"]

    def triple(d):
        return [x[lookup(d, k, layout, arm)] for k in p.SITES]

    t, v, j = triple("slot")
    a, b, c = triple("label")
    both = o + j - t - v
    paired = both - (o + c - a - b)
    return {
        "tag": o - t,
        "digits": o - v,
        "add_digits": j - t,
        "add_tag": j - v,
        "joint": both,
        "specific": paired,
        "label": o - c,
    }


def conditions(x, layout):
    contrasts = [contrast(x, layout, a) for a in ("live", "n0", "n1")]
    other = {d: np.abs(x["base"] - x[lookup(d, "other", layout)]) for d in p.MASKS}
    return contrasts, other


def compare(raw, n0, n1, distractor=None):
    checks = {
        "raw": r.bound(raw),
        "norm0": r.bound(raw - abs(n0)),
        "norm1": r.bound(raw - abs(n1)),
    }
    if distractor is not None:
        checks["other"] = r.bound(raw - distractor)
    return {"pass": all(q["pass"] for q in checks.values()), "tests": checks}


def evaluate(values, layout):
    changes, others = conditions(values, layout)
    terms = {}
    for k in changes[0]:
        noise = (
            others["slot"]
            if k in ("tag", "digits")
            else (others["label"] if k == "label" else None)
        )
        terms[k] = compare(*(s[k] for s in changes), noise)
    status = {k: v["pass"] for k, v in terms.items()}
    return {
        "terms": terms,
        "recovery": all(v for k, v in status.items() if k != "label"),
        "label": status["label"],
        "joint": status["joint"] and status["specific"],
    }, [{k: v[k] for k in ("joint", "specific")} for v in changes]


def decrease(a, b):
    terms = {
        k: compare(*(x[k] - y[k] for x, y in zip(a, b, strict=True)))
        for k in ("joint", "specific")
    }
    return {"pass": all(t["pass"] for t in terms.values()), "terms": terms}


def events(x, y, d, layout):
    base = WIN(x["base"])
    good = base == y[0]
    w = {k: WIN(x[lookup(d, k, layout)]) for k in (*p.SITES, "other")}
    tag = w["tag"] == y[1]
    digits = w["digits"] == y[1]
    both = w["both"]
    recovered = good & tag & digits & (both == y[0])
    whole = base[..., np.arange(16) ^ p.MASKS[d]]
    expected = y[int(d == "label")]
    count = lambda a: int(a.sum())
    return {
        "tracked": count(good),
        "double": count(good & tag & digits),
        "recover": count(recovered),
        "persistent": count(good & tag & digits & (both == y[1])),
        "recovered_and_whole_kept": count(recovered & (whole == y[0])),
        "whole_expected": count(good & (whole == expected)),
        "mimic_whole": count((both == whole) & (whole != 4)),
        "same_as_tag": count((both == w["tag"]) & (both != 4)),
        "kept_min": float(
            (((both == y[0]) & good).sum(0) / np.maximum(good.sum(0), 1)).min()
        ),
        "versions": {
            k: {
                "correct": count(q == y[2]),
                "ties": count(q == 4),
                "kept": count(good & (q == y[0])),
                "opposite": count(good & (q == y[1])),
                "winner_target": count(q == y[0]),
                "winner_rival": count(q == y[1]),
            }
            for k, q in w.items()
        },
    }


def sensitivity(x):
    from experiments.cale.courier_report import layout_gap

    return {
        a: {
            "fixed": layout_gap(x[a], x[a + ".fixed"]),
            "lock": layout_gap(x[a], x[a.replace(".live", ".lock")]),
        }
        for a in data.REAL
    }


def forecast(arms, cut):
    if cut not in (19, 23):
        return {}
    table = p.predictions(p.m.p.generate(next(iter(p.SEEDS))))["pattern"]
    out = {}
    for d in p.MASKS:
        for k in (*p.SITES, "other"):
            u = arms[d]["versions"][k]
            key = f"{cut}.{d}.{k}"
            out[key] = {
                model: u["winner_" + pred] for model, pred in table[key].items()
            }
    return out


def analyze_cut(cut, group):
    raw, y, refs = data.gather(group, cut)
    base = r.native(r.b.features(raw["base"], y))
    check(
        base == preflight.read(p.ROOT / "tandem-native.json")[group],
        "native gate changed",
    )
    detail = {}
    save = {}
    f = {k: r.b.features(x, y) for k, x in raw.items()}
    for layout in LAYOUTS:
        outcomes = {d: events(raw, y, d, layout) for d in p.MASKS}
        stats = {}
        save[layout] = {}
        for metric in METRICS:
            feature = {k: v[metric] for k, v in f.items()}
            stats[metric], save[layout][metric] = evaluate(feature, layout)
        detail[layout] = {
            "events": outcomes,
            "stats": stats,
            "prediction_hits": forecast(outcomes, cut),
        }
    return {
        "native": base,
        "detail": detail,
        "sensitivity": sensitivity(raw),
        "refs": refs,
    }, save


def one(group):
    records = {}
    trends = {}
    deltas = {}
    for depth in p.LAYERS:
        print("load", group, depth, file=sys.stderr, flush=True)
        records[str(depth)], deltas[depth] = analyze_cut(depth, group)
    for a, b in [(19, 23), *((v, v + 1) for v in p.LAYERS[:-1])]:
        trends[f"{a}-{b}"] = {
            layout: {
                k: decrease(deltas[a][layout][k], deltas[b][layout][k]) for k in METRICS
            }
            for layout in LAYOUTS
        }
    return {"levels": records, "decreases": trends}


def combine(groups):
    check(set(groups) == set(p.COHORTS), "missing study")
    eligible = all(
        q["native"]["pass"] for g in groups.values() for q in g["levels"].values()
    )
    decisions = {}
    slopes = {}
    for name, layouts in (("primary", LAYOUTS[:2]), ("prefix", LAYOUTS[2:])):
        decisions[name] = {}
        slopes[name] = {}
        for layer in map(str, p.LAYERS):
            values = [
                v["levels"][layer]["detail"][layout]
                for v in groups.values()
                for layout in layouts
            ]
            outcome = {
                k: {
                    m: eligible and all(v["stats"][m][k] for v in values)
                    for m in METRICS
                }
                for k in ("recovery", "label", "joint")
            }
            outcome["two_donors"] = all(
                all(outcome[k].values()) for k in ("recovery", "label")
            )
            outcome["strong_retention"] = (
                eligible and min(v["events"]["slot"]["kept_min"] for v in values) >= 0.9
            )
            decisions[name][layer] = outcome
        for k in groups["199"]["decreases"]:
            slopes[name][k] = {
                m: eligible
                and all(
                    g["decreases"][k][t][m]["pass"]
                    for t in layouts
                    for g in groups.values()
                )
                for m in METRICS
            }
    refs = [
        record
        for cohort in groups.values()
        for layer in cohort["levels"].values()
        for record in layer["refs"]
    ]
    counts = Counter()
    for row in refs:
        counts.update(row["trace"]["first"])
    check(len(refs) == 60 and sum(counts.values()) == 60 * 64 * 6, "incomplete trace")
    return {
        "distinct": p.history(),
        "all_native": eligible,
        "criteria": decisions,
        "decreases": slopes,
        "first_stage": dict(counts),
        "max_error": max(x["max_error"] for x in refs),
        "cohorts": groups,
    }


if __name__ == "__main__":
    if len(sys.argv) > 1:
        result = one(sys.argv[1])
    else:
        result = combine({k: one(k) for k in p.COHORTS})
    print(json.dumps(result, allow_nan=False, indent=2))
