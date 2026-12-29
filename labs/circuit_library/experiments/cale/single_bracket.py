"""Secondary prediction from study 214, tested on the otherwise unseen study 215 only."""

import json

import numpy as np

from experiments.cale import lab_plan, preflight
from experiments.cale import single_data as d
from experiments.cale import single_plan as p
from experiments.cale.causal_stats import check

PROTOCOL = {
    "status": "Secondary. Specified after the two 214 intervention filesets were inspected, during GPU acquisition of 215a and before reading any 215 intervention results. Original 215 baseline and intact BD results known. Only 215 tests this prediction. Does not change the primary outcomes or turn 95 path failure into success.",
    "question": "At output 23 after the two letter positions have been moved (L), does changing just the first closing bracket (U) favor the new answer for the first numeric slot but oppose it for the second? Compare U to its same-size neighbor V, the other closing bracket, and to L alone.",
    "pooled": "New letter versus strongest margin and signed unique win. For original 94 separately from equal-weight 95 masks 0,1,2,4, average within each of 96 lists over complementary pairs and both orders. Require LU over L and LV at slot 1. Test LU below both at slot 2 separately. Test first-minus-second interaction on both differences separately.",
    "identity": "For interaction tests also compare slot 1 and slot 2 carrying exactly the same original and new letters. Pair first ascending with second descending, and first descending with second ascending. Require both strata separately, both controls, both measures. The numbers and print order change together when letter identities are held fixed.",
    "statistics": "Use the existing 100000 stratified draws, positive adjusted lower bound at 0.025/2048, all four 24-list means positive, and both final expert settings on 215. Retain ties, all rows, and all failures. 214 descriptive only. Count all these contrasts and the original tests against the same cap.",
    "limits": "These two one-site additions are measured on L only. V matches the number of positions, not the norm. No U-only path control at 24 or U-specific matched direction at 23. Never interpret as sole storage or an unconditional necessity test.",
}


def contrast(values):
    out = {}
    for width, group in (("94", slice(0, 1)), ("95", slice(1, None))):
        for metric in ("choice", "margin"):

            def measure(a, group=group, metric=metric):
                return values[a][metric][:, group]

            for control in ("l", "lv"):
                v = measure("lu") - measure(control)
                u = v[:, :, :, 0]
                w = v[:, :, :, 1]
                for key, x in [
                    ("first", u),
                    ("second", -w),
                    ("difference", u - w),
                    ("same_lower", u[..., 0] - w[..., 1]),
                    ("same_higher", u[..., 1] - w[..., 0]),
                ]:
                    out[f"{width}.{key}/{metric}.{control}"] = x.reshape(96, -1).mean(1)
    return out


def study(root, group, tests):
    a, b = [d.half(root, seed) for seed in p.COHORTS[group]]
    y = d.labels(a[0] + b[0])
    check(np.all(y[:, :, :, 0] == y[:, :, :, 1, ::-1]), "not matching the same letters")
    z = np.concatenate([a[1], b[1]], axis=1).reshape(len(p.KEYS), *d.SHAPE, 4)
    scores = dict(zip(p.KEYS, z, strict=True))
    summary = {"files": lab_plan.digest(a[2] + b[2])}
    for name, suffix in (("live", ""), ("fixed", ".fixed")):
        values = {
            k: d.shared.strength(scores[k + suffix], y[..., ::-1])
            for k in ("l", "lv", "lu")
        }
        terms = contrast(values)
        summary[name] = (
            d.shared.tests(terms)
            if tests
            else {k: float(v.mean()) for k, v in terms.items()}
        )
    return summary


def report(root=p.ROOT):
    check(
        preflight.read(root / "single-bracket-plan.json") == PROTOCOL, "secondary drift"
    )
    main = preflight.read(root / "single-audit.json")
    a = study(root, "214", False)
    b = study(root, "215", True)
    for g, obj in [("214", a), ("215", b)]:
        check(
            obj["files"] == lab_plan.digest(main["studies"][g]["files"]), "mixed runs"
        )
    n = main["tests"] + sum(len(b[k]) for k in ("live", "fixed"))
    check(n <= d.shared.BUDGET, "budget")
    verdict = {}
    for group in sorted({k.split("/")[0] for k in b["live"]}):
        terms = [
            v["pass"]
            for mode in ("live", "fixed")
            for k, v in b[mode].items()
            if k.startswith(group + "/")
        ]
        check(len(terms) == 8, "incomplete")
        verdict[group] = all(terms)
    return {
        "protocol": lab_plan.digest(PROTOCOL),
        "total_tests": n,
        "discovery214": a,
        "test215": b,
        "verdict": verdict,
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
