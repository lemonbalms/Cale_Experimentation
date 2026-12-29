"""Whole-vocabulary endpoint and margin tests for independent and joint site effects."""

import json
from collections import Counter

import numpy as np

from experiments.cale import lab_plan, trio_stats
from experiments.cale import pivot_pair as p
from experiments.cale import pivot_relay_report as rr
from experiments.cale.causal_stats import check
from experiments.cale.pivot_branch_report import geometry


def joint(x, t):
    y = {a: d["other"][:, t].astype(int) for a, d in x.items()}
    valid = x["clean"]["native"][:, t].astype(bool)
    early = valid & ~y["none"].astype(bool) & y["live"].astype(bool)
    fixed = early & (y["pair"] == 1) & (y["rest"] == 0)
    for a in ("move", "plus", "minus"):
        fixed &= y[a] == 0
    counts = Counter(
        "".join(str(y[a][j]) for a in ("first", "second"))
        for j in np.flatnonzero(fixed)
    )
    native = {}
    for op in ("swap", "neutral", "zero"):
        lost = valid & (x[op]["native"][:, t] == 0)
        controls = (x[op + ".prev"]["native"][:, t] == 1) & (
            x[op + ".next"]["native"][:, t] == 1
        )
        native[op] = {
            "native_lost": int(lost.sum()),
            "intact_neighbors": int((lost & controls).sum()),
            "joint": int((fixed & lost & controls).sum()),
        }
    return {
        "early": int(early.sum()),
        "controlled": int(fixed.sum()),
        "first_second": dict(sorted(counts.items())),
        "native": native,
    }


def verdict(gates, tests, angles):
    check(len(tests) == 128, "family")
    out = {}
    for l in p.timing.PROMPTS:
        for t in range(2):

            def ok(*names, l=l, t=t):
                return all(
                    tests[f"{l}.{s}.{t}.{m}"]["pass"]
                    for s in names
                    for m in p.timing.METRICS
                )

            native = gates[l]["pass"]
            base = (
                native
                and ok("abs", "control", "late", "live", "pair", "loss")
                and angles[l][t]["pass"]
            )
            d = {"base": base}
            for site in ("first", "second"):
                for prefix in ("", "increment.", "drop."):
                    d[prefix + site] = base and ok(prefix + site)
            d["joint"] = d["increment.first"] and d["increment.second"]
            d["synergy"] = d["joint"] and ok("synergy")
            for op in ("swap", "neutral", "zero"):
                d["native." + op] = native and ok("native." + op)
            out.update({f"{l}.{k}.{t}": v for k, v in d.items()})
    return out


def gate(row):
    return rr.g.grade_pair({k: v[:, None, :] for k, v in row.items()}, 0)


def grade(x, a):
    g = {l: gate(v["clean"]) for l, v in x.items()}
    tests = trio_stats.evaluate(p.terms(x))
    return {
        "gate": g,
        "angles": a,
        "tests": tests,
        "verdict": verdict(g, tests, a),
        "scores": {l: rr.summarize(d) for l, d in x.items()},
        "joint": {l: [joint(d, t) for t in range(2)] for l, d in x.items()},
    }


def assemble(root, spec, key, audit, grader):
    scores = [None] * 384
    checks = [None] * 384
    hashes = {}
    for j in range(3):
        x = rr.r.read(root / ("pivot-" + spec.GROUPS[0]) / f"{key}-{j}.json", hashes)
        check(
            all(x[k] == v for k, v in spec.metadata(j).items())
            and (x["hooks"], x["recovery"])
            == (getattr(spec, "HOOKS", 1), getattr(spec, "RECOVERY", 16))
            and len(x["scores"]) == len(x["audit"]) == 128,
            "shard",
        )
        scores[j::3] = x["scores"]
        checks[j::3] = x["audit"]
    groups = {}
    for i, (tag, w) in enumerate(zip(spec.GROUPS, spec.panels(), strict=True)):
        data, details = {}, {}
        for j, l in enumerate(spec.timing.PROMPTS):
            start = 96 * (2 * i + j)
            rows = slice(start, start + 96)
            data[l] = rr.decode(w, scores[rows], spec.ARMS, spec.REPLAYS)
            details[l] = audit(checks[rows])
        groups[tag] = grader(data, details)
    both = {
        k: all(d["verdict"][k] for d in groups.values())
        for k in groups[spec.GROUPS[0]]["verdict"]
    }
    return {
        "plan": lab_plan.digest(spec.PLAN),
        "hashes": hashes,
        "cohorts": groups,
        "replicated": both,
        "across_templates": {
            k[2:]: v and both["B" + k[1:]]
            for k, v in both.items()
            if k.startswith("A.")
        },
    }


def main(root=p.ROOT):
    return assemble(root, p, "pair", geometry, grade)


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
