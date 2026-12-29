"""Does the 24th-layer substitution predict *which* answer the intervention gives?"""

import json
import sys

import numpy as np

from experiments.cale import carry_data as data
from experiments.cale import carry_plan as p
from experiments.cale import flank_exposure as stats
from experiments.cale import lab_plan, preflight
from experiments.cale import tandem_report as t
from experiments.cale.causal_stats import check

PLAN = {
    "timing": "Secondary after inspection of 204 only. 205 baseline was available and intervention execution was running remotely. Freeze before downloading any 205 intervention data. Do not rescue original size hypothesis with this test.",
    "scope": "For each placement independently, does retaining the two 24-tag states of a full context substitution reconstruct that particular endpoint more accurately than alternatives? An arbitrary direction can move the answer more without recovering a specific endpoint.",
    "distances": "For V and desired endpoint U: absolute difference in target-minus-rival margin, fraction of different winners (ties treated as fifth outcome), fraction of strict opposite endpoint letters. No filtering on A or B response. Use one observation per list averaging all 16 receiver masks, four positive panel means, lower 0.025/512 stratified paired bootstrap 100000 PCG64 291953. Always report all signed cell means.",
    "predictions": "In moved context, keep (A with B tags) is closer to B than A, block, and both keep rotations. Reciprocal block (B with A tags) is closer to A than B, keep, a nearby digit substitution and both block rotations. Require all three distances and both directions, live and fixed. Require zero replay differences. For aligned, expect margin closeness, no categorical claim without the full tests. Evaluate lock and lock_fixed separately. No claim about unique route or the cause of the difference between placements.",
    "contrast": "Also test the opposing possibility: actual context is less disruptive than rotations from A. Require smaller absolute margin change and fewer strict switches vs each of n0 and n1 for the both-tag intervention at 23. Test both placements separately. Never infer protection or a learned error-correcting rule from this contrast alone.",
    "baseline": "Report median absolute target vs rival score difference in A, paired mean difference aligned minus moved, and unmodified, A and B truth counts. Do not condition on this post-intervention difference or infer its causal role.",
    "parent": lab_plan.digest(p.RULES),
}
SIGNATURE = "3439eecb0f22595da9846be5f0746635719299fc383312db6cfbb0fa41be7cd0"


def panel(raw, y, l):
    x = {k: raw[data.names(l, k)] for k in p.ARMS}
    f = {k: t.r.b.features(v, y) for k, v in x.items()}
    w = {k: t.WIN(v) for k, v in x.items()}

    def distance(u, v):
        return {
            "margin": abs(f[u]["score"] - f[v]["score"]),
            "winner": (w[u] != w[v]).astype(float),
            "opposite": (f[u]["choice"] * f[v]["choice"] == -1).astype(float),
        }

    out = {}
    for key, target, others in [
        ("keep", "both", ("A", "block", "keep.n0", "keep.n1")),
        ("block", "A", ("both", "keep", "near", "block.n0", "block.n1")),
        ("both", "A", ("both.n0", "both.n1")),
    ]:
        d = distance(key, target)
        controls = {k: distance(k, target) for k in others}
        checks = {}
        for metric, v in d.items():
            if key == "both" and metric == "winner":
                continue
            tests = {k: stats.term(q[metric] - v) for k, q in controls.items()}
            checks[metric] = {
                "mean": float(v.mean()),
                "others": {k: float(q[metric].mean()) for k, q in controls.items()},
                "pass": all(q["pass"] for q in tests.values()),
                "tests": tests,
            }
        out[key] = {
            "pass": all(q["pass"] for q in checks.values()),
            "distances": checks,
        }
    gap = abs(f["A"]["score"])
    out["description"] = {
        "median": float(np.median(gap)),
        "correct": {k: int(f[k]["truth"].sum()) for k in ("A", "both")}
        | {"base": int(t.r.b.features(raw["base"], y)["truth"].sum())},
    }
    out["reconstruction"] = out["keep"]["pass"] and out["block"]["pass"]
    return out, gap


def group(g):
    by = {}
    margins = {}
    for mode in p.MODES:
        raw, y, refs = data.gather(g, mode)
        cases = {l: panel(raw, y, l) for l in data.LAYOUTS}
        by[mode] = {
            "refs": [q["trial"] for q in refs],
            "layouts": {l: v[0] for l, v in cases.items()},
        }
        margins[mode] = {l: v[1] for l, v in cases.items()}
    return {
        "modes": by,
        "gap": {
            l: stats.term(margins["aligned"][l] - margins["moved"][l])
            for l in data.LAYOUTS
        },
    }


if __name__ == "__main__":
    if sys.argv[1:] == ["seal"]:
        for seed in p.COHORTS["205"]:
            check(
                not list((p.ROOT / p.SEEDS[seed]).glob("trial-*.json")),
                "confirmation already collected",
            )
        obj = PLAN
    else:
        check(
            PLAN == preflight.read(p.ROOT / "carry-endpoint-plan.json")
            and SIGNATURE == lab_plan.digest(PLAN),
            "secondary criteria changed",
        )
        obj = {
            "plan": SIGNATURE,
            "groups": {k: group(k) for k in (sys.argv[1:] or p.COHORTS)},
        }
    print(json.dumps(obj, indent=2, allow_nan=False))
