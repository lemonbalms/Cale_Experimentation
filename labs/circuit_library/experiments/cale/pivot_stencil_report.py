"""Recover value-position swaps, omission effects and signed controls on held-out stems."""

import json

import numpy as np

from experiments.cale import pivot_arrow_report as r
from experiments.cale import pivot_stencil as p
from experiments.cale.causal_stats import check


def validate(row, plan):
    check(
        set(row) == {"scores", "turns", "delta"}
        and set(row["scores"]) == set(row["delta"]) == set(plan.ARMS)
        and set(row["turns"]) == set(plan.CONTROLS),
        "intervention coverage",
    )
    for k, sc in row["scores"].items():
        r.base.r.screen.validate(sc)
        d = r.base.r.numbers(row["delta"][k], (64,))
        if k == r.NATIVE:
            check(not d.any(), "native")
        if k == r.FULL:
            check(np.allclose(d[::2], -d[1::2], atol=1e-10, rtol=0), "pair swap")
    for gram in row["turns"].values():
        r.validate_gram(gram, (64,))


def diagnose(field, plan):
    return {
        "controls": {k: r.turns(field("turns", k)) for k in plan.CONTROLS},
        "signed": {
            k: (field("delta", k).mean(0) * [-1, 1]).tolist() for k in plan.ARMS
        },
    }


def block_terms(y, tag, full):
    key = tag + "."
    a, b = y[key + "only"], y[key + "omit"]
    return {
        key + k: v
        for k, v in {
            "only": a,
            "drop": full - b,
            "plus": a - y[key + "plus"],
            "minus": a - y[key + "minus"],
            "retain": a - 0.8 * full,
            "upper": 0.2 * full - b,
            "lower": 0.2 * full + b,
        }.items()
    }


def contrasts(y):
    z = y["all"]
    out = {"all": z}
    for tag in p.BLOCKS:
        out.update(block_terms(y, tag, z))
    for stage in p.STAGES:
        prefix = stage + "."
        for s in ("plus", "minus"):
            key = prefix + "all." + s
            out[key] = z - y[key]
        a, b, c, d, e = [
            y[prefix + k + ".only"] for k in ("58", "61", "63", "pair", "tail")
        ]
        out.update(
            {
                prefix + k: v
                for k, v in {
                    "late": b - a,
                    "late_drop": y[prefix + "58.omit"] - y[prefix + "61.omit"],
                    "add61": d - c,
                    "add63": d - b,
                    "extra": e - d,
                    "joint": d - b - c,
                    "opposite": b + c - d,
                }.items()
            }
        )
    out["before"] = y["pre.pair.only"] - y["post.pair.only"]
    out["after"] = -out["before"]
    check(len(out) == 105, "410 contrast count")
    return out


def passed(tests, *keys):
    return r.passed(tests, [m + "." + k for m in ("loss", "cue") for k in keys])


def site(tests, tag, ready):
    def ok(*keys):
        return passed(tests, *(tag + "." + k for k in keys))

    effect = ready and ok("only", "drop", "plus", "minus")
    return {"effect": effect, "relative": effect and ok("retain", "upper", "lower")}


def decide(tests, controls, eligible):
    sites = {}
    verdict = {}
    for stage in p.STAGES:
        prefix = stage + "."
        ref = prefix + "all"
        value = (
            eligible
            and controls[ref]
            and passed(tests, "all", ref + ".plus", ref + ".minus")
        )
        verdict[ref] = value
        for label in p.GROUPS:
            tag = prefix + label
            sites[tag] = site(tests, tag, value and controls[tag])
        for name, indices in (
            ("late", ("61", "58")),
            ("late_drop", ("61", "58")),
            ("add61", ("pair", "63")),
            ("add63", ("pair", "61")),
            ("extra", ("tail", "pair")),
            ("joint", ("61", "63", "pair")),
            ("opposite", ("61", "63", "pair")),
        ):
            key = prefix + name
            verdict[key] = (
                value
                and all(controls[prefix + k] for k in indices)
                and passed(tests, key)
            )
    for name in ("before", "after"):
        verdict[name] = all(
            verdict[s + ".all"] and controls[s + ".pair"] for s in p.STAGES
        ) and passed(tests, name)
    return verdict, sites


def analyze(rows, group, frame, j, plan, terms_for, decision):
    start = group * 8 + frame
    pair = [rows[i][1] for i in (start, start + 1)]
    anchors = [rows[i][0] for i in range(start // 4 * 4, start // 4 * 4 + 4)]
    controls = {
        k: all(x["controls"][k]["group"]["matched"] for x in anchors)
        for k in plan.CONTROLS
    }
    eligible = all(x["baseline"]["eligible"] for x in anchors)
    terms = {}
    means = {}
    for m in ("loss", "cue", "lead"):
        y = r.at(pair, m, j)
        means[m] = {k: float(v.mean()) for k, v in y.items()}
        if m != "lead":
            terms.update({m + "." + k: v for k, v in terms_for(y).items()})
    tests = r.assess(terms, plan.FAMILY)
    verdict, sites = decision(tests, controls, eligible)
    return {
        "means": means,
        "tests": tests,
        "strict": r.stop_tests(pair, j, plan),
        "eligible": eligible,
        "controls": controls,
        "verdict": verdict,
        "sites": sites,
    }


def replay(root, plan, key, index, count, terms_for, decision):
    return r.replay(
        root,
        plan,
        key,
        index,
        lambda row, i: validate(row, plan),
        lambda *args: analyze(*args, plan, terms_for, decision),
        count,
        lambda field: diagnose(field, plan),
    )


def main(root=p.ROOT):
    return replay(root, p, "stencil", 410, 10224, contrasts, decide)


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
