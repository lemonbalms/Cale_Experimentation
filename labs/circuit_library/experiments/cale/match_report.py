"""Require reproduction of the natural donor, matched controls and a path replay."""

import json
import sys

import numpy as np

from experiments.cale import lab_plan, preflight
from experiments.cale import lookup_report as r
from experiments.cale import match_data as data
from experiments.cale import match_plan as p
from experiments.cale import tandem_report as t
from experiments.cale.causal_stats import check

CUTOFF = 0.025 / 1024
CHANGED = ("letter", "number")
SAME = ("pair", "outside")
VIEWS = ("pooled", "front", "back")
METRICS = ("margin", "choice")


def verified():
    baseline = preflight.read(p.ROOT / "match-native.json")
    check(
        baseline == data.native() and all(baseline[g]["pass"] for g in p.COHORTS),
        "native gate",
    )
    return baseline


def lower(units):
    """Reuse exactly the same stratified list draws, in memory-bounded batches."""
    out = units[0].copy()
    varying = np.flatnonzero((units != units[0]).any(axis=0))
    for i in range(0, len(varying), 32):
        cols = varying[i : i + 32]
        out[cols] = np.quantile(r.weights() @ units[:, cols], CUTOFF, axis=0)
    return out


def tests(terms):
    """Preserve separate placement estimates. Statistical units are always lists."""
    check(bool(terms), "no contrasts")
    values = np.stack(list(terms.values()), axis=-1)
    check(values.shape[:3] == (96, 2, 16) and np.isfinite(values).all(), "panel")
    by_list = values.mean(axis=2)
    units = np.concatenate((by_list.mean(axis=1, keepdims=True), by_list), axis=1)
    lows = lower(units.reshape(96, -1)).reshape(3, -1)
    panels = units.reshape(4, 24, 3, -1).mean(axis=1)
    means = units.mean(axis=0)
    cells = values.mean(axis=0).reshape(32, -1)
    ok = (lows > 1e-12) & (panels.min(axis=0) > 0)
    return {
        name: {
            "cells": cells[:, i].round(9).tolist(),
            "positive": int((cells[:, i] > 0).sum()),
            **{
                view: {
                    "mean": round(float(means[j, i]), 10),
                    "lower": round(float(lows[j, i]), 10),
                    "panels": panels[:, j, i].round(10).tolist(),
                    "pass": bool(ok[j, i]),
                }
                for j, view in enumerate(VIEWS)
            },
        }
        for i, name in enumerate(terms)
    }


def summarize(x, y, layout, changed):
    truth, rival, forecast = y
    expected = rival if changed else truth
    samples = {"base": x["base"], "donor": x["donor"]}
    samples.update({arm: x[data.key(layout, arm)] for arm in p.ARMS})
    wins = {k: t.WIN(v) for k, v in samples.items()}
    valid = (wins["base"] == truth) & (wins["donor"] == expected)
    n = valid.sum(axis=0)
    check(n.min() >= 64, "native pair coverage")
    stats = {}
    signals = {}
    for arm, scores in samples.items():
        win = wins[arm]
        right = win == expected
        margin = (
            np.take_along_axis(scores, rival[..., None], axis=-1)[..., 0]
            - np.take_along_axis(scores, truth[..., None], axis=-1)[..., 0]
        )
        choice = (win == rival).astype(float) - (win == truth).astype(float)
        signals[arm] = {"margin": margin, "choice": choice, "win": win}
        subset = (valid & right).sum(axis=0)
        stats[arm] = {
            "margin": float(margin.mean()),
            "choice": float(choice.mean()),
            "truth": int((win == truth).sum()),
            "rival": int((win == rival).sum()),
            "ties": int((win == 4).sum()),
            "forecast": int((win == forecast).sum()),
            "target_on_valid": int(subset.sum()),
            "min_fraction": float((subset / n).min()),
            "donor_agreement": int((win == wins["donor"]).sum()),
            "donor_exact": int((scores == samples["donor"]).all(axis=-1).sum()),
            "mean_l1": float(abs(scores - samples["donor"]).sum(axis=-1).mean()),
            "base_to_rival": int(((wins["base"] == truth) & (win == rival)).sum()),
            "rival_to_base": int(((wins["base"] == rival) & (win == truth)).sum()),
        }
        if arm in ("edit", "block", "keep"):
            stats[arm]["valid_cells"] = subset.tolist()
            stats[arm]["natural_cells"] = right.sum(axis=0).tolist()
    return {
        "both_correct": int(valid.sum()),
        "valid_cells": n.tolist(),
        "arms": stats,
        "retention": None if changed else stats["edit"]["min_fraction"] >= 0.9,
    }, signals


def distance(sample, reference, metric):
    if metric == "margin":
        return abs(sample["margin"] - reference["margin"])
    return (sample["win"] != reference["win"]).astype(float)


def contrasts(z, metric, changed):
    """Every difference is signed so positive supports the declared prediction."""
    e = z["edit"]
    if not changed:
        return {"retention.favors_original": -e[metric]}
    terms = {
        "primary.favors_rival": e[metric],
        "path.block_favors_original": -z["block"][metric],
        "path.keep_favors_rival": z["keep"][metric],
    }
    for control in ("base", "edit.n0", "edit.n1", "other"):
        terms["primary.exceeds." + control] = e[metric] - z[control][metric]
    for label, arm, ref, controls in (
        ("primary.donor", "edit", "donor", ("base", "edit.n0", "edit.n1", "other")),
        ("path.block", "block", "base", ("edit", "block.n0", "block.n1", "near")),
        (
            "path.keep_donor",
            "keep",
            "donor",
            ("base", "block", "keep.n0", "keep.n1", "other"),
        ),
        ("path.keep_edit", "keep", "edit", ("base", "block", "keep.n0", "keep.n1")),
    ):
        for control in controls:
            terms[label + "." + control] = distance(
                z[control], z[ref], metric
            ) - distance(z[arm], z[ref], metric)
    return terms


def analyze(samples):
    terms = {}
    for mode, z in samples.items():
        donor, site = mode.split("-")
        for metric in METRICS:
            for name, diff in contrasts(z, metric, donor in CHANGED).items():
                terms[mode + "." + name + "." + metric] = diff
            if donor not in CHANGED:
                continue
            for neutral in SAME:
                other = samples[neutral + "-" + site]
                check(
                    np.array_equal(z["base"][metric], other["base"][metric]), "unpaired"
                )
                terms[mode + ".specificity." + neutral + "." + metric] = (
                    z["edit"][metric] - other["edit"][metric]
                )
            if site != "both":
                alt = samples[donor + "-" + ("digits" if site == "tag" else "tag")]
                terms[mode + ".comparison.direct." + metric] = (
                    z["edit"][metric] - alt["edit"][metric]
                )
                terms[mode + ".comparison.distance." + metric] = distance(
                    alt["edit"], z["donor"], metric
                ) - distance(z["edit"], z["donor"], metric)
    return tests(terms)


def decision(results, modes, views):
    def ok(mode, family):
        rows = [
            q for k, q in results.items() if k.startswith(mode + "." + family + ".")
        ]
        check(bool(rows), "missing family")
        return all(q[view]["pass"] for q in rows for view in views)

    answer = {}
    for site in p.SITES:
        unchanged = [d + "-" + site for d in SAME]
        direction = all(ok(m, "retention") for m in unchanged)
        strong = all(modes[m]["retention"] for m in unchanged)
        for d in CHANGED:
            mode = d + "-" + site
            primary = ok(mode, "primary")
            path = ok(mode, "path")
            specific = ok(mode, "specificity")
            answer[mode] = {
                "primary": primary,
                "path": path,
                "route": primary and path,
                "unchanged_direction": direction,
                "unchanged_90": strong,
                "displacement": specific,
                "selective_route": primary and path and specific and direction,
                "strong_selective_route": primary
                and path
                and specific
                and direction
                and strong,
            }
            if site != "both":
                answer[mode]["beats_opposite"] = ok(mode, "comparison")
    return answer


def cohort(group, baseline):
    inputs, records = {}, {layout: {} for layout in p.LAYOUTS}
    witnesses = {layout: {} for layout in p.LAYOUTS}
    base = None
    for mode in p.MODES:
        print(group, mode, file=sys.stderr, flush=True)
        x, y, refs = data.gather(group, mode, baseline)
        if base is None:
            base = x["base"]
        check(np.array_equal(x["base"], base), "native drift")
        inputs[mode] = refs
        for layout in p.LAYOUTS:
            record, signal = summarize(x, y, layout, mode.split("-")[0] in CHANGED)
            records[layout][mode] = record
            witnesses[layout][mode] = signal

    layouts = {}
    for layout, items in witnesses.items():
        results = analyze(items)
        modes = records[layout]
        layouts[layout] = {
            "modes": modes,
            "tests": results,
            "pooled": decision(results, modes, ("pooled",)),
            "placements": decision(results, modes, VIEWS),
        }
    return {"inputs": inputs, "layouts": layouts}


def jointly(groups, layouts, key):
    votes = [
        group["layouts"][layout][key] for group in groups.values() for layout in layouts
    ]
    return {
        mode: {name: all(vote[mode][name] for vote in votes) for name in row}
        for mode, row in votes[0].items()
    }


def build():
    original = verified()
    groups = {group: cohort(group, original[group]) for group in p.COHORTS}
    return {
        "native": lab_plan.digest(original),
        "rules": lab_plan.digest(p.RULES),
        "alpha": CUTOFF,
        "joint": {
            key: {
                name: jointly(groups, layouts, key)
                for name, layouts in (
                    ("live_fixed", ("live", "fixed")),
                    ("locked", ("lock", "lock_fixed")),
                )
            }
            for key in ("pooled", "placements")
        },
        "groups": groups,
    }


if __name__ == "__main__":
    print(json.dumps(build(), allow_nan=False, separators=(",", ":")))
