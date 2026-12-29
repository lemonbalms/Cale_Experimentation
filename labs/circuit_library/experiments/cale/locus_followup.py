"""248. Additional contrasts chosen after seeing only 246a. Keep 247 sealed.

No new forward passes. Treat the whole 246 cohort as discovery. Read 247 once
as a held-out test of these hypotheses, never as two fresh replications.
"""

import json

import numpy as np

from experiments.cale import lab_plan, preflight, trio_stats
from experiments.cale import locus_data as data
from experiments.cale import locus_plan as p
from experiments.cale import locus_report as report
from experiments.cale import locus_stats as stats
from experiments.cale.causal_stats import check

RULES = {
    "original": lab_plan.digest(p.RULES),
    "origin": "Inspection of the first 48 lists in 246a. Preserve all primary tests. Discovery data 246, held-out 247. No new lists. No refit or subgroup selection.",
    "interaction": "Outcome y is first-slot native accuracy or strongest-rival margin averaged over the two letter orders. D = (keep55 - all) - (clean - only55). D>0 means the benefit of leaving 55 intact is larger when other positions use the altered projection. Require D>0, larger D than 62, both shams at 55, and the second-slot D at 55. Test accuracy and gap as separate families, with all five controls per metric. All paired within list. Non-additivity at an output does not by itself locate another source.",
    "key": "With other two keys restored and 31 V restored, test whether adding only (k-a) at 31 REDUCES original-letter wins and margins relative to V alone and each rotation of (k-a). Require all three for each metric. Do not infer that K is detrimental when the interaction is present.",
    "scope": "16 extra comparisons per cohort. 2*(104+16)+16=256. Use the already declared one-sided lower bound 0.025/256 and all four stratum means. Apply arithmetic to every list. Never count the two cohorts as two independent confirmations of these new comparisons.",
    "training": ["locus-246a", "locus-246b"],
    "validation": ["locus-247a", "locus-247b"],
}


def contrasts(z, cut):
    def delta(kind, pos):
        return (z[f"{kind}.keep{pos}"] - z[kind + ".all"]) - (
            z["clean"] - z[f"{kind}.only{pos}"]
        )

    target = delta("erase", 55)
    controls = {
        "positive": np.zeros_like(target),
        "other": delta("erase", 62),
        "sham1": delta("sham1", 55),
        "sham2": delta("sham2", 55),
    }
    terms = {}
    for idx, label in ((2, "accuracy"), (3, "gap")):
        suffix = ".margin" if idx == 3 else ".choice"
        for name, control in controls.items():
            terms[f"{label}.{name}" + suffix] = (target[idx] - control[idx], 0)
        terms[f"{label}.slot" + suffix] = (target[idx] - target[idx + 2], 0)
    for arm, name in (("value", "value"), ("key+", "plus"), ("key-", "minus")):
        for metric, scale in (("choice", 2), ("margin", 1)):
            terms[f"key.{metric}.{name}.{metric}"] = (
                (cut[arm][metric] - cut["key"][metric]) / scale,
                0,
            )
    check(
        len(terms) == 16 and 2 * (104 + len(terms)) + 16 == p.RULES["budget"],
        "follow-up budget",
    )
    return terms


def score(rows, y):
    arms = [r["weights"] for r in rows]
    z = {k: stats.weight_vectors(stats.readmap.measure(arms, y, k)) for k in p.WEIGHTS}
    cut, _ = stats.key_metrics(rows, y, "cut")
    terms = contrasts(z, cut)
    tests = trio_stats.evaluate(terms)
    verdict = {}
    for group in ("accuracy", "gap", "key.choice", "key.margin"):
        values = [v["pass"] for k, v in tests.items() if k.startswith(group + ".")]
        check(len(values) == (3 if group.startswith("key") else 5), "test count")
        verdict[group] = all(values)
    return {"tests": tests, "verdict": verdict}


def main(root):
    edits, hashes = report.checked(root)
    original = preflight.read(p.ROOT / "locus-report.json")
    check(
        original["hashes"] == hashes and original["rules"] == RULES["original"],
        "original evidence",
    )
    return {
        "rules": lab_plan.digest(RULES),
        "parent": lab_plan.digest(original),
        "discovery": score(*data.group(edits, "246")),
        "held_out": score(*data.group(edits, "247")),
    }


if __name__ == "__main__":
    print(json.dumps(main(p.ROOT), indent=2, allow_nan=False))
