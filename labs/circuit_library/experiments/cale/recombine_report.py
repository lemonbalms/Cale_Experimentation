"""Test the four predeclared answers, including a recombination distinct from both inputs."""

import json
import sys

import numpy as np

from experiments.cale import lab_plan, preflight
from experiments.cale import match_data as previous
from experiments.cale import match_report as stats
from experiments.cale import recombine_data as d
from experiments.cale import recombine_plan as p
from experiments.cale.causal_stats import check

VIEWS = ("pooled", "left", "right")
CHANGED = ("cross", "aligned")
UNCHANGED = ("other.cross", "other.aligned", "other.cue", "queried.cue")
SITES = ("queried", "other")


def reference(z, side):
    """The answer to the receiver prompt with exactly one physical flip."""
    return z[..., np.arange(8) ^ (1 << p.SIDES.index(side)), :]


def combine(a, b, left):
    check(a.shape == b.shape == (*left.shape, 4), "score layout")
    return np.where(left[..., None], a, b)


def prepare(trials, layout, gold):
    """Pair by receiver identity. Never choose the transplanted site by model scores."""
    check(gold["original"].shape == d.SHAPE, "input shape")
    return partition(trials, layout, gold["original"])


def partition(trials, layout, original):
    """Construct exactly the same arms for a complete cohort or one sealed half."""
    check(original.shape in (d.SHAPE, (48, 4, 8)), "partition shape")
    left = original < 2
    base = trials["cross-left"]["base"]
    samples = {"base": base}
    for role in SITES:
        use_left = left if role == "queried" else ~left
        samples[role + ".reference"] = combine(
            reference(base, "left"), reference(base, "right"), use_left
        )
        for donor in p.DONORS:
            a, b = (trials[donor + "-" + side] for side in p.SIDES)
            for item in (a, b):
                check(np.array_equal(item["base"], base), "mixed reference")
            check(
                np.array_equal(
                    a[previous.key(layout, "other")], b[previous.key(layout, "edit")]
                )
                and np.array_equal(
                    b[previous.key(layout, "other")], a[previous.key(layout, "edit")]
                ),
                "homologous drift",
            )
            for arm in p.ARMS:
                if arm == "other":
                    continue
                key = previous.key(layout, arm)
                samples[f"{role}.{donor}.{arm}"] = combine(a[key], b[key], use_left)
    return samples


def score_summary(z, gold, expected, valid):
    choice = d.strength(z, expected)
    win = choice["win"]
    totals = {key: int((win == y).sum()) for key, y in gold.items()}
    totals["ties"] = int((win == 4).sum())
    check(sum(totals.values()) == win.size, "answer partition")
    counts = valid.sum(0)
    hit = win == expected
    retained = (valid & hit).sum(0)
    check(counts.min() > 0, "empty native intersection")
    swapped = np.take_along_axis(z, gold["swapped"][..., None], axis=-1)
    original = np.take_along_axis(z, gold["original"][..., None], axis=-1)
    return {
        "choices": totals,
        "swapped_minus_original": float((swapped - original).mean()),
        "margin": float(choice["margin"].mean()),
        "signed_win": float(choice["choice"].mean()),
        "predicted": int(hit.sum()),
        "predicted_cells": hit.sum(0).tolist(),
        "predicted_on_valid": int(retained.sum()),
        "valid_hits": retained.tolist(),
        "minimum_fraction": float((retained / counts).min()),
    }


def summary(samples, gold):
    """Display the correct-native subset separately. It never selects a contrast."""
    rows = {}
    y = gold["original"]
    base = samples["base"]
    for role in SITES:
        for donor, mask in p.DONORS.items():
            changed = donor != "cue" and role == "queried"
            expected = gold["swapped"] if changed else y
            target = base if donor == "cue" else samples[role + ".reference"]
            source = base[..., np.arange(8) ^ mask, :]
            donor_gold = y[..., np.arange(8) ^ mask]
            valid = (
                (d.WIN(base) == y)
                & (d.WIN(target) == expected)
                & (d.WIN(source) == donor_gold)
            )
            arms = {
                arm: samples[f"{role}.{donor}.{arm}"]
                for arm in p.ARMS
                if arm != "other"
            }
            other = "other" if role == "queried" else "queried"
            arms["other"] = samples[f"{other}.{donor}.edit"]
            arms.update({"base": base, "donor": source, "reference": target})
            results = {
                arm: score_summary(z, gold, expected, valid) for arm, z in arms.items()
            }
            wins = {arm: d.WIN(arms[arm]) for arm in ("base", "edit", "keep", "block")}
            switched = (
                (wins["base"] == y) & (wins["edit"] == expected) & (expected != y)
            )
            rows[role + "." + donor] = {
                "valid": int(valid.sum()),
                "valid_cells": valid.sum(0).tolist(),
                "arms": results,
                "retention": None
                if changed
                else results["edit"]["minimum_fraction"] >= 0.90,
                "switch": int(switched.sum()),
                "switch_restored": int((switched & (wins["block"] == y)).sum()),
                "switch_kept": int((switched & (wins["keep"] == expected)).sum()),
                "switch_both": int(
                    (switched & (wins["block"] == y) & (wins["keep"] == expected)).sum()
                ),
            }
    return rows


def contrasts(samples, gold):
    """Orient every comparison toward its declared answer, including path controls."""
    terms = {}
    primary = ("base", "edit.n0", "edit.n1", "other", "cue")
    y = gold["original"]
    target = gold["swapped"]
    for donor in CHANGED:
        z = {arm: samples[f"queried.{donor}.{arm}"] for arm in p.ARMS if arm != "other"}
        z.update(
            {
                "base": samples["base"],
                "reference": samples["queried.reference"],
                "other": samples[f"other.{donor}.edit"],
                "cue": samples["queried.cue.edit"],
            }
        )
        # All distances use the same target and its strongest competing logit in each arm.
        a = {k: d.strength(v, target) for k, v in z.items()}
        original = d.strength(z["block"], y)
        for metric in stats.METRICS:

            def add(key, v, donor=donor, metric=metric):
                terms[f"{donor}.{key}.{metric}"] = v

            edit = a["edit"][metric]
            add("primary.favors_swap", edit)
            add("path.original_after_block", original[metric])
            add("path.swap_after_keep", a["keep"][metric])
            for control in primary:
                add("primary.exceeds." + control, edit - a[control][metric])
            for prefix, arm, ref, controls in (
                ("primary.reference", "edit", "reference", primary),
                (
                    "path.block",
                    "block",
                    "base",
                    ("edit", "near", "block.n0", "block.n1"),
                ),
                (
                    "path.keep_reference",
                    "keep",
                    "reference",
                    ("base", "block", "keep.n0", "keep.n1", "other"),
                ),
                (
                    "path.keep_edit",
                    "keep",
                    "edit",
                    ("base", "block", "keep.n0", "keep.n1"),
                ),
            ):
                err = stats.distance(a[arm], a[ref], metric)
                for ctrl in controls:
                    add(
                        prefix + "." + ctrl,
                        stats.distance(a[ctrl], a[ref], metric) - err,
                    )
    for mode in UNCHANGED:
        a = d.strength(samples[mode + ".edit"], y)
        for metric in stats.METRICS:
            terms["preserve." + mode + "." + metric] = a[metric]
    check(len(terms) == 112, "contrast count")
    return terms


def placements(terms, y):
    """Group the 16 cells per queried pair for testing. Return cells in input order."""
    check(y.shape == d.SHAPE, "cell layout")
    side = y // 2
    expected = (np.arange(4)[:, None] // 2) ^ (np.arange(8)[None, :] // 4)
    check((side == expected).all(), "mixed queried pairs")
    order = np.argsort(expected.ravel(), kind="stable")
    grouped = {
        name: x.reshape(96, 32)[:, order].reshape(96, 2, 16)
        for name, x in terms.items()
    }
    out = stats.tests(grouped)
    undo = np.argsort(order)
    for row in out.values():
        row["cells"] = np.asarray(row["cells"])[undo].reshape(4, 8).tolist()
        row["left"] = row.pop("front")
        row["right"] = row.pop("back")
    return out


def decide(results, records, views=VIEWS):
    flags = {}
    for donor in CHANGED:
        for family, count in (("primary", 22), ("path", 30)):
            name = donor + "." + family
            rows = [v for k, v in results.items() if k.startswith(name + ".")]
            check(len(rows) == count, "incomplete contrasts")
            flags[name] = all(q[view]["pass"] for q in rows for view in views)
    preserve = [v for k, v in results.items() if k.startswith("preserve.")]
    check(len(preserve) == 8, "incomplete controls")
    flags["preserved_direction"] = all(
        r[view]["pass"] for r in preserve for view in views
    )
    flags["preserved_90"] = all(records[k]["retention"] for k in UNCHANGED)
    flags["transfer"] = all(flags[k + ".primary"] for k in CHANGED)
    flags["route"] = flags["transfer"] and all(flags[k + ".path"] for k in CHANGED)
    flags["selective_route"] = flags["route"] and flags["preserved_direction"]
    flags["strong_selective_route"] = flags["selective_route"] and flags["preserved_90"]
    return flags


def assess(trials, layout, gold):
    samples = prepare(trials, layout, gold)
    records = summary(samples, gold)
    results = placements(contrasts(samples, gold), gold["original"])
    return {
        "modes": records,
        "tests": results,
        "pooled": decide(results, records, ("pooled",)),
        "placements": decide(results, records),
    }


def cohort(group, baseline):
    z, refs, gold = d.original(group)
    check(refs == baseline["references"], "different native data")
    trials, inputs = {}, {}
    for mode in p.MODES:
        print(group, mode, file=sys.stderr, flush=True)
        trials[mode], inputs[mode] = d.gather(group, mode, refs)
        check(np.array_equal(trials[mode]["base"], z), "wrong baseline")
    return {
        "inputs": inputs,
        "layouts": {layout: assess(trials, layout, gold) for layout in p.LAYOUTS},
    }


def joint(groups, layouts, key):
    votes = [groups[g]["layouts"][layout][key] for g in p.COHORTS for layout in layouts]
    check(all(set(v) == set(votes[0]) for v in votes), "decision mismatch")
    return {k: all(v[k] for v in votes) for k in votes[0]}


def build():
    native = preflight.read(p.ROOT / "recombine-native.json")
    check(
        native == d.native() and all(native[g]["pass"] for g in p.COHORTS),
        "native gate",
    )
    groups = {g: cohort(g, native[g]) for g in p.COHORTS}
    return {
        "native": lab_plan.digest(native),
        "rules": lab_plan.digest(p.RULES),
        "alpha": stats.CUTOFF,
        "joint": {
            key: {
                name: joint(groups, layouts, key)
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
