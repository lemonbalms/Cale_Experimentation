"""Isolate the effect of preceding digits at the second of two candidate labels.

Compare original and number-swapped pairs within each label arrangement.
The paired GPU assertions on the first label are necessary for this interpretation.
"""

import hashlib
import json
import sys

import numpy as np

from experiments.cale import lab_plan, preflight
from experiments.cale import match_data as data
from experiments.cale import match_plan as p
from experiments.cale import match_report as stats
from experiments.cale.causal_stats import check

ARMS = ("edit", "keep")
MODES = ("number-tag", "letter-tag", "pair-tag")
COMPARISONS = ("N-O", "L-P")
PLAN_HASH = "bde85813c8a2367fa4f660e611e58602ea7f62ac9cee7eb2781f39ebd12bffb7"


def matched_distances(lengths):
    number, letter, pair = (lengths[k] for k in MODES)
    check(
        number.shape == letter.shape == pair.shape
        and number.ndim == 2
        and number.shape[1] == 2,
        "expected two sites",
    )
    check(
        not number[:, 0].any() and np.array_equal(letter[:, 0], pair[:, 0]),
        "first tag changed",
    )
    check(
        np.isfinite([number, letter, pair]).all()
        and min(v.min() for v in lengths.values()) >= 0,
        "nonfinite or negative displacement",
    )
    return {
        "rows": len(number),
        "nonzero_second": int((number[:, 1] > 0).sum()),
        "mean_second": float(number[:, 1].mean()),
    }


def audit_sizes(group, inputs):
    summaries = []
    for half, seed in enumerate(p.COHORTS[group]):
        folder = p.ROOT / p.SEEDS[seed]
        for j in range(3):
            lengths = {}
            order = None
            for mode in MODES:
                obj = preflight.read(folder / f"trial-{mode}-{j}.json")
                check(
                    lab_plan.digest(obj) == inputs[mode][half * 3 + j]["trial"],
                    "changed trial",
                )
                if order is None:
                    order = obj["ids"]
                check(
                    obj["ids"] == order
                    and len(order) == 512
                    and len(obj["logs"]) == 64,
                    "misaligned trial",
                )
                lengths[mode] = np.concatenate(
                    [data.rotations(record["edit"], 2) for record in obj["logs"]]
                )
            summaries.append(matched_distances(lengths))
    check(sum(v["rows"] for v in summaries) == 3072, "partial length audit")
    return summaries


def first_slot(rows):
    """Use the actual answer in the printed options, independent of earlier task labels."""
    values = []
    for i, r in enumerate(rows):
        index = r["letters"].index("ABCD"[r["prompt_gold"]])
        check(
            index // 2 == r["region"]
            and r["options"][index] == r["list"][-1 if r["suffix"] else 0],
            "wrong candidate",
        )
        for src in (i, i ^ 1):
            a = rows[src]
            b = rows[src ^ 2]
            start = r["region"] * 2
            check(
                a["question"] == b["question"]
                and a["letters"] == b["letters"]
                and [j for j in range(4) if a["options"][j] != b["options"][j]]
                == [start, start + 1],
                "change outside candidates",
            )
        values.append(index % 2 == 0)
    first = np.asarray(values).reshape(96, 2, 16)
    check((first.sum(2) == 8).all(), "position imbalance")
    return first


def paired(z, contrast, arm, metric):
    if contrast == "N-O":
        return z["number-tag"][arm][metric] - z["number-tag"]["base"][metric]
    check(contrast == "L-P", "unknown contrast")
    return z["letter-tag"][arm][metric] - z["pair-tag"][arm][metric]


def terms(z):
    primary, diagnostics = {}, {}
    for contrast in COMPARISONS:
        for metric in stats.METRICS:
            block = paired(z, contrast, "block", metric)
            for arm in ARMS:
                key = f"{contrast}.{arm}.{metric}"
                value = paired(z, contrast, arm, metric)
                primary[key + ".direction"] = value
                for control in (arm + ".n0", arm + ".n1", "other", "block"):
                    primary[key + ".beats." + control] = value - paired(
                        z, contrast, control, metric
                    )
                diagnostics[key + ".absolute_reduction"] = abs(value) - abs(block)
    check(len(primary) == 40 and len(diagnostics) == 8, "contrast set")
    return primary, diagnostics


def decide(tests, views=stats.VIEWS):
    flags = {}
    for contrast in COMPARISONS:
        for arm in ARMS:
            for metric in stats.METRICS:
                key = f"{contrast}.{arm}.{metric}"
                subset = [r for k, r in tests.items() if k.startswith(key + ".")]
                check(len(subset) == 5, "missing control")
                flags[key] = all(r[view]["pass"] for view in views for r in subset)
    flags["both"] = all(flags.values())
    return flags


def analyze(z, first):
    """Never use the original-correct subset to select the list-level effects."""
    for metric in (*stats.METRICS, "win"):
        check(
            all(
                np.array_equal(z[k]["base"][metric], z[MODES[0]]["base"][metric])
                for k in MODES
            ),
            "different baseline",
        )
    primary, diagnostics = terms(z)
    tests = stats.tests(primary)
    slots = {}
    for label, mask in (("first", first), ("second", ~first)):
        correct = mask & (z[MODES[0]]["base"]["choice"] == -1)
        slots[label] = {
            "rows": int(mask.sum()),
            "original": int(correct.sum()),
            "switches": {
                k: int((correct & (z[k]["edit"]["choice"] == 1)).sum()) for k in MODES
            },
            "means": {
                k: float(v[mask].mean())
                for k, v in primary.items()
                if k.endswith(".direction")
            },
        }
    return {
        "tests": tests,
        "descriptive": stats.tests(diagnostics),
        "slots": slots,
        "pooled": decide(tests, ("pooled",)),
        "placements": decide(tests),
    }


def cohort(group, native, prior):
    first = first_slot([r for seed in p.COHORTS[group] for r in p.generate(seed)])
    series = {layout: {} for layout in p.LAYOUTS}
    for mode in MODES:
        x, labels, refs = data.gather(group, mode, native)
        check(refs == prior["inputs"][mode], "changed inputs")
        for layout in p.LAYOUTS:
            summary, z = stats.summarize(x, labels, layout, not mode.startswith("pair"))
            check(
                summary == prior["layouts"][layout]["modes"][mode],
                "different parent summary",
            )
            series[layout][mode] = z
    sizes = audit_sizes(group, prior["inputs"])
    layouts = {l: analyze(v, first) for l, v in series.items()}
    return {
        "sizes": sizes,
        "layouts": layouts,
        "joint": {
            name: {
                k: all(layouts[l]["placements"][k] for l in variants)
                for k in layouts["live"]["placements"]
            }
            for name, variants in (
                ("live_fixed", ("live", "fixed")),
                ("locked", ("lock", "lock_fixed")),
            )
        },
    }


def build():
    plan = (p.ROOT / "MATCH_CONTEXT_PLAN.md").read_bytes()
    check(hashlib.sha256(plan).hexdigest() == PLAN_HASH, "changed protocol")
    native = stats.verified()
    prior = preflight.read(p.ROOT / "match-audit.json")
    check(
        prior["native"] == lab_plan.digest(native)
        and prior["rules"] == lab_plan.digest(p.RULES),
        "parent metadata",
    )
    groups = {}
    for group in p.COHORTS:
        print(group, file=sys.stderr)
        groups[group] = cohort(group, native[group], prior["groups"][group])
    return {
        "primary": lab_plan.digest(prior),
        "plan_sha256": PLAN_HASH,
        "groups": groups,
        "exploratory": "206",
        "confirmation": "207",
        "confirmed": groups["207"]["joint"]["live_fixed"]["both"],
        "both_cohorts": all(v["joint"]["live_fixed"]["both"] for v in groups.values()),
    }


if __name__ == "__main__":
    print(json.dumps(build(), allow_nan=False, separators=(",", ":")))
