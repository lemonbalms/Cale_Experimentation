"""Recheck parent scores, then distinguish the realized additions in one causal edit."""

import json

import numpy as np

from experiments.cale import lab_plan, preflight
from experiments.cale import match_data as old
from experiments.cale import match_plan as parent
from experiments.cale import match_report as stats
from experiments.cale import recombine_data as ranking
from experiments.cale import write24_plan as p
from experiments.cale.causal_stats import check


def key(layout, arm):
    check(layout in parent.LAYOUTS and arm in p.BRANCHES, "unregistered branch")
    return old.key(layout, "keep").replace(".keep", "." + arm)


def validate(x, previous):
    check(
        set(x) == set(p.KEYS) and np.array_equal(x["base"], previous["base"]),
        "different baseline",
    )
    for layout in parent.LAYOUTS:
        check(
            np.array_equal(x[key(layout, "m0")], x["base"])
            and np.array_equal(x[key(layout, "m7")], previous[old.key(layout, "keep")]),
            "broken endpoint replay",
        )


def read_half(seed, records, parent_digest):
    rows = parent.generate(seed)
    out = np.full((len(p.KEYS), 1536, 4), np.nan)
    refs = []
    for j, record in enumerate(records):
        obj = preflight.read(parent.ROOT / f"write24-{seed}-{j}.json")
        ids = [i for i, r in enumerate(rows) if r["block"] % 3 == j]
        check(
            obj["audit"] == parent_digest
            and obj["parent"] == record["trial"]
            and obj["plan"] == lab_plan.digest(p.PLAN)
            and obj["seed"] == seed
            and obj["job"] == j
            and obj["keys"] == p.KEYS
            and obj["ids"] == [rows[i]["id"] for i in ids],
            "incompatible trial",
        )
        values = np.asarray(obj["scores"])
        check(values.shape == (len(p.KEYS), 512, 4), "trial shape")
        out[:, ids] = values
        logs = obj["logs"]
        check(len(logs) == 64, "missing controls")
        details = {}
        for label in ("pass", "cut"):
            measures = [v[label] for v in logs]
            size = np.stack([old.rotations(v, 2) for v in measures])
            details[label] = {
                "cosines": old.cosines(measures),
                "mean_size": size.mean((0, 1)).tolist(),
                "max_error": max(v["error"] for v in measures),
                "unchanged": int((size == 0).all(-1).sum()),
            }
        times = [0, *obj["layers"], obj["seconds"]]
        check(
            len(times) == 7 and np.isfinite(times).all() and min(np.diff(times)) >= 0,
            "timer",
        )
        refs.append(
            {
                "file": lab_plan.digest(obj),
                "parent": record["trial"],
                "control": details,
                "seconds": times[-1],
            }
        )
    check(np.isfinite(out).all(), "incomplete scores")
    return out.reshape(len(p.KEYS), 48, 2, 16, 4), refs


def gather(group, previous, records, parent_digest):
    check(len(records) == 6, "parent partitions")
    halves = [
        read_half(seed, records[3 * j : 3 * j + 3], parent_digest)
        for j, seed in enumerate(parent.COHORTS[group])
    ]
    x = dict(zip(p.KEYS, np.concatenate([v for v, _ in halves], axis=1), strict=True))
    validate(x, previous)
    return x, [ref for _, part in halves for ref in part]


def contrasts(samples, y, swapped):
    signals = {k: ranking.strength(v, swapped) for k, v in samples.items()}
    terms = {}
    for label, arm, endpoint, controls in (
        ("pass", "m1", "m7", p.PASS_CONTROLS),
        ("cut", "m6", "m0", p.CUT_CONTROLS),
    ):
        pref = (
            signals
            if label == "pass"
            else {k: ranking.strength(v, y) for k, v in samples.items()}
        )
        for metric in stats.METRICS:
            terms[f"{label}.direction.{metric}"] = pref[arm][metric]
            diff = stats.distance(signals[arm], signals[endpoint], metric)
            for comparison in controls:
                terms[f"{label}.beats.{comparison}.{metric}"] = (
                    pref[arm][metric] - pref[comparison][metric]
                )
                terms[f"{label}.closer.{comparison}.{metric}"] = (
                    stats.distance(signals[comparison], signals[endpoint], metric)
                    - diff
                )
    check(len(terms) == 52, "missing contrast")
    return terms


def effects(values):
    """Exact inclusion/exclusion in outcome space. These are descriptive."""
    parts = [values[f"m{i}"] for i in range(8)]
    out = {}
    for i in range(1, 8):
        lower = [parts[j] for j in range(i) if j & i == j]
        parts[i] = parts[i] - sum(lower)
        name = "+".join(v for bit, v in enumerate(p.PARTS) if i & (1 << bit))
        out[name] = float(parts[i].mean())
    check(np.allclose(sum(parts), values["m7"], rtol=0, atol=1e-10), "factorial")
    return out


def describe(samples, y, swapped, donor):
    z = {name: ranking.strength(v, swapped) for name, v in samples.items()}
    natural = ranking.strength(donor, swapped)
    base = z["m0"]["win"]
    keep = z["m7"]["win"]
    switched = (base == y) & (keep == swapped)
    arms = {}
    for name, s in z.items():
        win = s["win"]
        orig = ranking.strength(samples[name], y)
        arms[name] = {
            "original": int((win == y).sum()),
            "swapped": int((win == swapped).sum()),
            "ties": int((win == 4).sum()),
            "other": int(((win != y) & (win != swapped) & (win != 4)).sum()),
            "swapped_margin": float(s["margin"].mean()),
            "original_margin": float(orig["margin"].mean()),
            "shifted": int(((base == y) & (win == swapped)).sum()),
            "kept_switch": int((switched & (win == swapped)).sum()),
            "reset_switch": int((switched & (win == y)).sum()),
            "intact_donor_choice": int((win == natural["win"]).sum()),
            "intact_donor_error": float(stats.distance(s, natural, "margin").mean()),
            "matches_keep": int((win == keep).sum()),
        }
    return {
        "arms": arms,
        "switches": int(switched.sum()),
        "pass_and_cut": int(
            (switched & (z["m1"]["win"] == swapped) & (z["m6"]["win"] == y)).sum()
        ),
        "effects": {
            k: effects({arm: v[k] for arm, v in z.items()}) for k in stats.METRICS
        },
    }


def decide(tests, views=stats.VIEWS):
    flags = {}
    for part, count in (("pass", 30), ("cut", 22)):
        rows = [r for k, r in tests.items() if k.startswith(part + ".")]
        check(len(rows) == count, "missing criteria")
        flags[part] = all(row[v]["pass"] for row in rows for v in views)
    flags["both"] = flags["pass"] and flags["cut"]
    return flags


def grade(samples, y, swapped, donor):
    result = describe(samples, y, swapped, donor)
    tests = stats.tests(contrasts(samples, y, swapped))
    result.update(
        {
            "tests": tests,
            "pooled": decide(tests, ("pooled",)),
            "placements": decide(tests),
        }
    )
    return result


def build():
    plan = preflight.read(parent.ROOT / "write24-plan.json")
    check(plan == p.PLAN, "changed protocol")
    audit = preflight.read(parent.ROOT / "match-audit.json")
    p.parent_gate(audit)
    check(audit == stats.build(), "parent results changed")
    parent_digest = lab_plan.digest(audit)
    cohorts = {}
    baseline = stats.verified()
    for group in parent.COHORTS:
        previous, labels, records = old.gather(group, p.MODE, baseline[group])
        check(records == audit["groups"][group]["inputs"][p.MODE], "parent references")
        x, refs = gather(group, previous, records, parent_digest)
        layouts = {}
        for layout in parent.LAYOUTS:
            samples = {arm: x[key(layout, arm)] for arm in p.BRANCHES}
            layouts[layout] = grade(samples, *labels[:2], previous["donor"])
        cohorts[group] = {"sources": refs, "layouts": layouts}
    joint = {}
    for bg, views in (
        ("live_fixed", ("live", "fixed")),
        ("locked", ("lock", "lock_fixed")),
    ):
        joint[bg] = {
            flag: all(
                g["layouts"][v]["placements"][flag]
                for g in cohorts.values()
                for v in views
            )
            for flag in ("pass", "cut", "both")
        }
    return {
        "audit": parent_digest,
        "plan": lab_plan.digest(plan),
        "alpha": stats.CUTOFF,
        "groups": cohorts,
        "joint": joint,
    }


if __name__ == "__main__":
    print(json.dumps(build(), allow_nan=False, separators=(",", ":")))
