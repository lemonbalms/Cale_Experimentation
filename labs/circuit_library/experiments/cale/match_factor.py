"""Secondary prediction for partial transfers of a truth-preserving pair.

Freeze before opening intervention scores. The original match_plan outcomes
are not altered. The truth of an intact donor is not the truth of a hybrid.
"""

import json
import sys

from experiments.cale import lab_plan, preflight
from experiments.cale import match_data as data
from experiments.cale import match_plan as p
from experiments.cale import match_report as report
from experiments.cale.causal_stats import check

PARTS = {"tag": "letter", "digits": "number"}
SINGLE = ("tag", "digits")
PLAN = {
    "timing": "Secondary protocol after both native gates and launch on 206, before any intervention scores were read for 206 or 207. Motivated by 199/200 and 204/205. Does not replace the full-donor predictions, primary endpoint or failure rules.",
    "primary": lab_plan.digest(p.RULES),
    "studies": {str(k): v for k, v in p.SIGNED.items()},
    "intervention": "All receivers. From the same intact pair-swapped donor (mask 3), replace either both tag states, all four digit states or all six. A pure complete-answer copy or unchanged response predicts the original letter throughout. A factorized edit predicts rival, rival, original. For the first two, the intact tag-only or number-only swap (mask 1 or 2) supplies the corresponding natural margin and winner. Compare on every row. Distinguish true pair truth, hypothetical hybrid truth and actual model choice.",
    "single": "For tag-only and digits-only substitutions from the pair, rerun all signed match_plan primary and path contrasts with that component's intact natural target instead of the pair donor. Include nonzero preference, both matched rotations, homologous, near, block, keep and exact replays. Report direct mean distance to both possible single-change donors. They share a correct answer. To distinguish their score profiles test the appropriate margin is closer than the other one for edit and keep, separately from the choice hypothesis.",
    "combination": "For both edit and keep, require pair-both to favor original and match pair donor more closely than pair-tag and pair-digits. Test the interaction tag+digits-both-base on the rival-minus-original scale. Require >0, larger than same contrast under both rotations, corresponding outside and unrelated site, and larger than block. Repeat for signed choice. Report exact simultaneous rival,rival,original on all 3072 rows and compare it to original,original,original, rotations, block, unrelated and outside. Count ties and third choices as failures of both patterns. No filtering for native correctness.",
    "decision": "For a compositional choice claim require both pair single-site primary decisions AND all combination tests at edit AND original letter-tag and number-digits primary decisions. For path also require both single-site path decisions and all combination tests at keep and original matching routes. Report margin-profile discrimination separately. No implication of source selectivity, parameter location or exclusivity. This comparison uses existing interventions only. It does not measure a direct cross-donor splice.",
    "statistics": "As in match_plan, list as paired unit. Require mean of each 24-list panel and lower 0.025/1024 bound from 100000 stratified PCG64 291953 draws to exceed zero for every required component in each cohort and both live and fixed layouts. Report front/back and prefix lock as separate sensitivity checks. Separate secondary family, intersection for each compound claim.",
}


def pattern(series, arm, pair="pair"):
    v = [series[pair + "-" + site][arm]["choice"] for site in p.SITES]
    first, second, both = v
    return {
        "partial": ((first == 1) & (second == 1) & (both == -1)).astype(float),
        "whole": ((first == -1) & (second == -1) & (both == -1)).astype(float),
    }


def interaction(series, arm, metric, donor="pair"):
    a, b, joint = [series[donor + "-" + site] for site in p.SITES]
    return a[arm][metric] + b[arm][metric] - joint[arm][metric] - a["base"][metric]


def single_terms(series, site):
    z = series["pair-" + site]
    donor = PARTS[site]
    natural = series[donor + "-" + site]["donor"]
    opposite = series[("number" if site == "tag" else "letter") + "-" + site]["donor"]
    out, counts = {}, {}
    for metric in report.METRICS:
        tests = report.contrasts({**z, "donor": natural}, metric, True)
        out.update({k + "." + metric: v for k, v in tests.items()})
    for arm in ("edit", "keep"):
        own, other, complete = [
            report.distance(z[arm], ref, "margin")
            for ref in (natural, opposite, z["donor"])
        ]
        out["profile." + arm] = other - own
        counts[arm] = {
            "own_error": float(own.mean()),
            "other_error": float(other.mean()),
            "pair_error": float(complete.mean()),
            "own_agreement": int((z[arm]["win"] == natural["win"]).sum()),
        }
    return out, counts


def combined(series, arm):
    rows = [series["pair-" + site] for site in p.SITES]
    joint = rows[-1]
    out = {}
    controls = {
        "n0": (arm + ".n0", "pair"),
        "n1": (arm + ".n1", "pair"),
        "unrelated": ("other", "pair"),
        "outside": (arm, "outside"),
        "block": ("block", "pair"),
    }
    patterns = pattern(series, arm)
    counts = {k: int(v.sum()) for k, v in patterns.items()}
    out["patterns"] = patterns["partial"] - patterns["whole"]
    for name, args in controls.items():
        control = pattern(series, *args)["partial"]
        out["patterns." + name] = patterns["partial"] - control
        counts[name] = int(control.sum())
    for metric in report.METRICS:
        out["joint." + metric] = -joint[arm][metric]
        for k, site in enumerate(SINGLE):
            out[site + ".pair." + metric] = report.distance(
                rows[k][arm], joint["donor"], metric
            ) - report.distance(joint[arm], joint["donor"], metric)
        observed = interaction(series, arm, metric)
        out["interaction." + metric] = observed
        for name, (control, donor) in controls.items():
            out["interaction." + name + "." + metric] = observed - interaction(
                series, control, metric, donor
            )
    return out, counts


def evaluate(series):
    entries = {}
    comparisons = {}
    for key in (*SINGLE, "edit", "keep"):
        analysis = single_terms if key in SINGLE else combined
        tests, entries[key] = analysis(series, key)
        comparisons.update({key + "." + name: value for name, value in tests.items()})
    return {"counts": entries, "tests": report.tests(comparisons)}


def verdict(layout, decision, views):
    def passed(prefix):
        required = [v for k, v in layout["tests"].items() if k.startswith(prefix + ".")]
        check(required, "missing family")
        return all(v[view]["pass"] for v in required for view in views)

    result = {}
    for site, donor in PARTS.items():
        result[site] = passed(site + ".primary")
        result[site + "_path"] = result[site] and passed(site + ".path")
        result[site + "_profile"] = passed(site + ".profile")
        result[site + "_direct"] = decision[donor + "-" + site]["primary"]
        result[site + "_direct_path"] = decision[donor + "-" + site]["route"]
    result["edit"] = passed("edit")
    result["keep"] = passed("keep")
    result["choice"] = result["edit"] and all(
        result[s] and result[s + "_direct"] for s in SINGLE
    )
    result["path"] = (
        result["choice"]
        and result["keep"]
        and all(result[s + "_path"] and result[s + "_direct_path"] for s in SINGLE)
    )
    return result


def study(group, native, primary):
    series = {k: {} for k in p.LAYOUTS}
    for mode in p.MODES:
        x, y, refs = data.gather(group, mode, native)
        check(refs == primary["inputs"][mode], "changed inputs")
        for layout in p.LAYOUTS:
            counts, values = report.summarize(
                x, y, layout, mode.split("-")[0] in report.CHANGED
            )
            check(counts == primary["layouts"][layout]["modes"][mode], "count drift")
            series[layout][mode] = values
    results = {}
    for layout, raw in series.items():
        print(group, layout, file=sys.stderr, flush=True)
        item = evaluate(raw)
        for key, views in (("pooled", ("pooled",)), ("placements", report.VIEWS)):
            item[key] = verdict(item, primary["layouts"][layout][key], views)
        results[layout] = item
    return results


def agreement(groups, key, layouts):
    votes = [v[k][key] for v in groups.values() for k in layouts]
    return {name: all(v[name] for v in votes) for name in votes[0]}


def build():
    lock = preflight.read(p.ROOT / "match-factor-plan.json")
    check(PLAN == lock, "changed protocol")
    native = report.verified()
    original = preflight.read(p.ROOT / "match-audit.json")
    check(
        original["rules"] == PLAN["primary"]
        and original["native"] == lab_plan.digest(native),
        "different primary",
    )
    groups = {k: study(k, native[k], original["groups"][k]) for k in p.COHORTS}
    return {
        "plan": lab_plan.digest(PLAN),
        "original": lab_plan.digest(original),
        "joint": {
            k: {
                "live_fixed": agreement(groups, k, ("live", "fixed")),
                "locked": agreement(groups, k, ("lock", "lock_fixed")),
            }
            for k in ("pooled", "placements")
        },
        "groups": groups,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            PLAN if sys.argv[1:] == ["plan"] else build(),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
